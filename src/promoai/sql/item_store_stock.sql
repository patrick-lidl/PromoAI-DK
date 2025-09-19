WITH
    CTE_STORES AS (
        SELECT
            fil.client_id AS CLIENT_ID
            -- ,fil.wh_id AS WH_ID
            ,fil.store_id AS STORE_ID
            ,fil.move_to_store_id AS MOVE_TO_STORE_ID
            ,fil.orig_store_nr AS ORIG_STORE_NR
        FROM
            UAPC.DATA_SHARED_LDL.P_LEW_MART_MSI_V_ORG_STORE_MERGE AS fil
        WHERE
            -- only BGES, remove duplicates
            fil.ASPECT_ID = 1
            AND fil.CLIENT_ID = {{client_id}}
    ),
    CTE_ITEM AS (
        SELECT
            itm.CLIENT_ID
            ,itm.ITEM_ID
            ,itm.ORIG_ITEM_NR
            ,uwg.ITEMGROUP_INT_ID -- WGI_ID
        FROM
            UAPC.DATA_SHARED_LDL.P_LEW_MART_MSI_V_ITM_ITEM itm
            LEFT JOIN UAPC.DATA_SHARED_LDL.P_LEW_MART_MSI_V_ITM_SUBITEMGROUP uwg ON uwg.SUBITEMGROUP_ID = itm.SUBITEMGROUP_ID
        WHERE
            1 = 1
            AND itm.CLIENT_ID = {{client_id}}
            -- remove non-food
            AND uwg.ITEMGROUP_INT_ID NOT IN (70, 7)
    )

SELECT
    itm_st.client_id as CLIENT_ID
    ,fil_mov.ORIG_STORE_NR
    ,fil_mov.MOVE_TO_STORE_ID as STORE_ID
    ,itm_st.DAT_FORMDATE
    ,itm_st.ITEM_ID
    ,CTE_ITEM.orig_item_nr as SRC_ORIG_ITEM_NR
    /*
    In some cases, the stock can be negative, set to 0 here
    example:
        Pre-Stock system: 50
        Pre-Stock actual: 100
        Sales: 75
        Post-Stock system: -25
        Post-Stock actual: 25
    */
    -- End of Day stock
    ,CAST(
        SUM(
            CASE
                WHEN itm_st.QTY_STC_REAL > 0 THEN itm_st.QTY_STC_REAL
                ELSE 0
            END
        ) AS FLOAT
    ) AS STOCK_EOD_PCS
    -- Start of Day stock is assumed to be the EOD stock of the previous day
    ,CAST(
        LAG(
            SUM(
                CASE
                    WHEN itm_st.QTY_STC_REAL > 0 THEN itm_st.QTY_STC_REAL
                    ELSE 0
                END
            ),
            1
        ) OVER (PARTITION BY itm_st.CLIENT_ID, fil_mov.ORIG_STORE_NR, CTE_ITEM.ORIG_ITEM_NR ORDER BY itm_st.DAT_FORMDATE)
        AS FLOAT
    ) AS STOCK_SOD_PCS

FROM
    UAPC.DATA_SHARED_LDL.P_LEW_MART_MSI_V_STC_STORE_ITEM AS itm_st
    
    -- Artikelinformationen
    JOIN CTE_ITEM ON CTE_ITEM.CLIENT_ID = itm_st.CLIENT_ID
    AND CTE_ITEM.ITEM_ID = itm_st.ITEM_ID
    
    -- Filialinformationen
    JOIN CTE_STORES AS stores ON stores.STORE_ID = itm_st.STORE_ID
    AND stores.CLIENT_ID = itm_st.CLIENT_ID
    
    -- Nachfolgerfiliale
    JOIN (
        SELECT DISTINCT
            CTE_STORES.MOVE_TO_STORE_ID,
            CTE_STORES.ORIG_STORE_NR
        FROM
            CTE_STORES
        WHERE
            CTE_STORES.MOVE_TO_STORE_ID = CTE_STORES.STORE_ID
    ) AS fil_mov ON fil_mov.MOVE_TO_STORE_ID = stores.MOVE_TO_STORE_ID
    
    JOIN (
        SELECT
            SRC_ORIG_ITEM_NR
            ,START_DAY
            ,END_DAY
        FROM
            {{"APT_PROMO_EXTRACT"|expand_table_name}}
            WHERE DATE < '{{train_date|add_days(7)}}'
    ) apt ON itm_st.SRC_ORIG_ITEM_NR = apt.SRC_ORIG_ITEM_NR
    -- day before start day of promotion is relevant for the start of day stock of the first promo day
    -- which is the lag of the end of day stock of the day before
    AND itm_st.DAT_FORMDATE BETWEEN DATEADD(DAY, -1, apt.START_DAY) AND apt.END_DAY

WHERE
    1 = 1
    /*
    If stock data should not be included, this statement will evaluate to false and return an empty table.
    Infrastructure API does not allow a dynamic input, therefore a table must be returned,
    which in this case is just an empty one
    */
    {{ ' -- ' if include_stock_data else ''}} AND 1 = 2
    -- in foreign currency countries, duplicates due to one entry for EUR and one for nat CURR
    AND itm_st.CURRENCY_ISO_CD = 'EUR'
    -- country filter
    AND itm_st.CLIENT_ID = {{client_id}}
    -- item / store / date filter
    -- AND CTE_ITEM.ORIG_ITEM_NR = 12125
    -- AND fil_mov.ORIG_STORE_NR = 274
    AND itm_st.DAT_FORMDATE >= '{{first_date_in_scope}}'
    AND itm_st.DAT_FORMDATE < '{{train_date|add_days(7)}}'
GROUP BY ALL;