WITH
    CTE_STORES AS (
        SELECT
            fil.client_id AS CLIENT_ID,
            fil.wh_id AS WH_ID,
            fil.store_id AS STORE_ID,
            fil.move_to_store_id AS MOVE_TO_STORE_ID,
            fil.orig_store_nr AS ORIG_STORE_NR
        FROM
            UAPC.DATA_SHARED_LDL.P_LEW_MART_MSI_V_ORG_STORE_MERGE AS fil
        WHERE
            -- only BGES, remove duplicates
            fil.aspect_id = 1
    ),
    CTE_ITEM AS (
        SELECT
            itm.CLIENT_ID,
            itm.ITEM_ID,
            itm.ORIG_ITEM_NR,
            uwg.ITEMGROUP_INT_ID AS WGI_ID
        FROM
            UAPC.DATA_SHARED_LDL.P_LEW_MART_MSI_V_ITM_ITEM itm
            LEFT JOIN UAPC.DATA_SHARED_LDL.P_LEW_MART_MSI_V_ITM_SUBITEMGROUP uwg ON uwg.SUBITEMGROUP_ID = itm.SUBITEMGROUP_ID
    )
SELECT
    itm_st.client_id as CLIENT_ID,
    fil_mov.ORIG_STORE_NR,
    fil_mov.MOVE_TO_STORE_ID,
    itm_st.DAT_FORMDATE,
    itm_st.ITEM_ID,
    CTE_ITEM.orig_item_nr as SRC_ORIG_ITEM_NR,
    SUM(
        CASE
            WHEN itm_st.QTY_STC_REAL > 0 THEN itm_st.QTY_STC_REAL
            ELSE 0
        END
    ) AS FOOD_STOCK_PCS,
    SUM(
        CASE
            WHEN itm_st.QTY_STC_REAL < 0 THEN itm_st.QTY_STC_REAL
            ELSE 0
        END
    ) AS NEG_FOOD_STOCK_PCS
FROM
    UAPC.DATA_SHARED_LDL.P_LEW_MART_MSI_V_STC_STORE_ITEM AS itm_st
    -- Artikelinformationen
    JOIN CTE_ITEM ON CTE_ITEM.client_id = itm_st.client_id
    AND CTE_ITEM.item_id = itm_st.item_id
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
    ) AS fil_mov ON fil_mov.move_to_store_id = stores.move_to_store_id
WHERE
    1 = 1
    -- in foreign currency, one entry for EUR and one for nat CURR, remove duplicates
    AND itm_st.CURRENCY_ISO_CD = 'EUR'
    -- remove non-food
    AND CTE_ITEM.WGI_ID NOT IN (70, 7)
    -- country filter
    AND itm_st.CLIENT_ID = {{client_id}}
    --- item / store / date filter
    -- AND CTE_ITEM.ORIG_ITEM_NR = 12125
    -- AND fil_mov.ORIG_STORE_NR = 274
    AND itm_st.DAT_FORMDATE >= '{{first_date_in_scope}}'
    AND itm_st.DAT_FORMDATE < '{{train_date|add_days(7)}}'
GROUP BY
    1,
    2,
    3,
    4,
    5,
    6;