with vat as(
    select ITEM_ID as ITEM_SID,
        (PCT_VAT / 100) as PCT_VAT,
        -- we divide by 100 since it is in percent
        VAL_DEPOSIT
    from UAPC.DATA_SHARED_LDL.P_LEW_MART_MSI_AC_V_ITM_ITEM vat_data
        inner join UAPC.DATA_SHARED_LDL.P_LEW_CORE_T_WAWI_REF_VAT reference on vat_data.vat_id = reference.VAT_ID
    where vat_data.client_id = {{client_id}}
        and reference.client_id = {{client_id}}
),
wawi_cte AS (
    SELECT *,
           SUBSTRING(BUYING_LIST_TYPE_DESC, 1, CHARINDEX(' ', BUYING_LIST_TYPE_DESC) - 1) AS ASSORTMENT_TYPE,
           SUBSTRING(BUYING_LIST_TYPE_DESC, CHARINDEX(' ', BUYING_LIST_TYPE_DESC) + 1, LEN(BUYING_LIST_TYPE_DESC)) AS BRAND_TYPE_CD
    FROM UAPC.DATA_SHARED_LDL.P_LEW_CORE_T_WAWI_ITM_ITEM
),
hierarchy AS (
    SELECT *,
           CASE
               WHEN SRC_ITEMGRP_INT_CD = 70 THEN
                   CASE
                       WHEN SRC_SUBITEMGRP_CD >= 300 THEN 'HARTWARE'
                       ELSE 'TEXTIL'
                   END
               ELSE SUB_ITEM_GRP_NAME
           END AS SUB_ITEM_GRP_NAME_NEW
    FROM UAPC.DATA_SHARED_LDL.P_LEW_BIL_V_ITEM_HIERARCHY
    WHERE client_id = {{client_id}}
      AND src_dat_valid_from = (
          SELECT MAX(src_dat_valid_from)
          FROM UAPC.DATA_SHARED_LDL.P_LEW_BIL_V_ITEM_HIERARCHY AS sub
          WHERE sub.client_id = {{client_id}}
            AND sub.src_orig_item_nr = UAPC.DATA_SHARED_LDL.P_LEW_BIL_V_ITEM_HIERARCHY.src_orig_item_nr
      )
      and SUB_ITEM_GRP_NAME != 'Verkauf, Artikel nicht in WaWi angelegt' -- remove deleted items
),
MAX_TABLE_HIERARCHY as (
    select distinct trim(hierarchy.SRC_ORIG_ITEM_NR) as SRC_ORIG_ITEM_NR,
        hierarchy.ITEM_SID
    from UAPC.DATA_SHARED_LDL.P_LEW_BIL_V_ITEM_HIERARCHY as hierarchy
    inner join (
        select trim(hierarchy.SRC_ORIG_ITEM_NR) as SRC_ORIG_ITEM_NR, max(SRC_DAT_VALID_FROM) as SRC_DAT_VALID_FROM
        from UAPC.DATA_SHARED_LDL.P_LEW_BIL_V_ITEM_HIERARCHY as hierarchy
        where client_id = {{client_id}}
        group by all
    ) as max_date
        on max_date.SRC_ORIG_ITEM_NR = trim(hierarchy.SRC_ORIG_ITEM_NR)
        and max_date.SRC_DAT_VALID_FROM = hierarchy.SRC_DAT_VALID_FROM
        where client_id = {{client_id}}
),

sizes as(
    select max(CASE_FACTOR_EURO) as CASE_FACTOR_EURO,
        max(CASE_SIZE_DEC) as CASE_SIZE_DEC,
        MAX_TABLE_HIERARCHY.SRC_ORIG_ITEM_NR
    from UAPC.DATA_SHARED_LDL.P_LEW_CORE_T_WAWI_ITM_ITEM_WH
        inner join MAX_TABLE_HIERARCHY on MAX_TABLE_HIERARCHY.item_sid = P_LEW_CORE_T_WAWI_ITM_ITEM_WH.item_sid
    where DAT_REC_END = '9999-12-31' -- this means only taking the ones in effect
        and client_id = {{client_id}}
    group by MAX_TABLE_HIERARCHY.SRC_ORIG_ITEM_NR
),

shelflife as (
    select cast(max(DUR_SHELFLIFE_DAY_STORE) as float) as SHELFLIFE_STORE,
           cast(max(PERIOD_ID_SHELFLIFE_CUST) as float) as SHELFLIFE_CUSTOMER,
        SRC_ORIG_ITEM_NR
    from UAPC.DATA_SHARED_LDL.P_LEW_BIL_V_ITEM_SHELFLIFE data
        inner join MAX_TABLE_HIERARCHY using(ITEM_SID)
    where DUR_SHELFLIFE_DAY_STORE is not null
      and client_id = {{client_id}}
    group by all
)

/* Takes all info we need from P_LEW_BIL_V_ITEM_HIERARCHY
 on SRC_ORIG_ITEM_NR level. In most cases all ITEM_SID belonging to one SRC_ORIG_ITEM_NR
 so just taking first is pragmatic solution*/
select distinct trim(hierarchy.SRC_ORIG_ITEM_NR) as SRC_ORIG_ITEM_NR,
    FIRST_VALUE(hierarchy.SRC_FAMILYGRP_CD) OVER (
        PARTITION BY trim(hierarchy.SRC_ORIG_ITEM_NR)
        ORDER BY hierarchy.ITEM_SID
    ) as SRC_FAMILYGRP_CD,
    FIRST_VALUE(hierarchy.SUB_ITEM_GRP_NAME) OVER (
        PARTITION BY trim(hierarchy.SRC_ORIG_ITEM_NR)
        ORDER BY hierarchy.ITEM_SID
    ) as SUB_ITEM_GRP_NAME,
    FIRST_VALUE(hierarchy.ITEM_GRP_INT_NAME) OVER (
        PARTITION BY trim(hierarchy.SRC_ORIG_ITEM_NR)
        ORDER BY hierarchy.ITEM_SID
    ) as ITEM_GRP_INT_NAME,
    FIRST_VALUE(hierarchy.SRC_ITEMGRP_INT_CD) OVER (
        PARTITION BY trim(hierarchy.SRC_ORIG_ITEM_NR)
        ORDER BY hierarchy.ITEM_SID
    ) as SRC_ITEMGRP_INT_CD,
     FIRST_VALUE(wawi_cte.ITEM_SHORT_DESC_1) OVER (
        PARTITION BY trim(hierarchy.SRC_ORIG_ITEM_NR)
        ORDER BY hierarchy.ITEM_SID
    ) as ITEM_NAME,
    FIRST_VALUE(wawi_cte.WEIGHT
    ) OVER (
        PARTITION BY trim(hierarchy.SRC_ORIG_ITEM_NR)
        ORDER BY hierarchy.ITEM_SID
    ) as WEIGHT,
    FIRST_VALUE(wawi_cte.ASSORTMENT_TYPE
    )
     OVER (
        PARTITION BY trim(hierarchy.SRC_ORIG_ITEM_NR)
        ORDER BY hierarchy.ITEM_SID
    ) as ASSORTMENT_TYPE,
    FIRST_VALUE(wawi_cte.BRAND_TYPE_CD
    )
     OVER (
        PARTITION BY trim(hierarchy.SRC_ORIG_ITEM_NR)
        ORDER BY hierarchy.ITEM_SID
    ) as BRAND_TYPE_CD,
    FIRST_VALUE(brand_type_table.BRAND_TYPE_DESCR_SV
    )
     OVER (
        PARTITION BY trim(hierarchy.SRC_ORIG_ITEM_NR)
        ORDER BY hierarchy.ITEM_SID
    ) as BRAND_TYPE,
    cast(
        FIRST_VALUE(sizes.CASE_FACTOR_EURO) OVER (
            PARTITION BY trim(hierarchy.SRC_ORIG_ITEM_NR)
            ORDER BY hierarchy.ITEM_SID
        ) as float
    ) as CASE_FACTOR_EURO,
    cast(
        FIRST_VALUE(sizes.CASE_SIZE_DEC) OVER (
            PARTITION BY trim(hierarchy.SRC_ORIG_ITEM_NR)
            ORDER BY hierarchy.ITEM_SID
        ) as float
    ) as CASE_SIZE_DEC,
    cast(
        FIRST_VALUE(vat.PCT_VAT) OVER (
            PARTITION BY trim(hierarchy.SRC_ORIG_ITEM_NR)
            ORDER BY hierarchy.ITEM_SID
        ) as float
    ) as VAT,
    cast(
        FIRST_VALUE(vat.VAL_DEPOSIT) OVER (
            PARTITION BY trim(hierarchy.SRC_ORIG_ITEM_NR)
            ORDER BY hierarchy.ITEM_SID
        ) as float
    ) as CONTAINER_DEPOSIT_VALUE,
    FIRST_VALUE(wawi_cte.PACKAGETYPE_DESC) OVER (
        PARTITION BY trim(hierarchy.SRC_ORIG_ITEM_NR)
        ORDER BY hierarchy.ITEM_SID
    ) as PACKAGE,
    FIRST_VALUE(shelflife.SHELFLIFE_STORE) OVER (
        PARTITION BY trim(hierarchy.SRC_ORIG_ITEM_NR)
        ORDER BY hierarchy.ITEM_SID
    ) as SHELFLIFE_STORE,
    FIRST_VALUE(shelflife.SHELFLIFE_CUSTOMER) OVER (
        PARTITION BY trim(hierarchy.SRC_ORIG_ITEM_NR)
        ORDER BY hierarchy.ITEM_SID
    ) as SHELFLIFE_CUSTOMER
FROM hierarchy
INNER JOIN MAX_TABLE_HIERARCHY ON MAX_TABLE_HIERARCHY.item_sid = hierarchy.item_sid
LEFT JOIN vat ON MAX_TABLE_HIERARCHY.item_sid = vat.item_sid
LEFT JOIN wawi_cte ON MAX_TABLE_HIERARCHY.item_sid = wawi_cte.item_sid
LEFT JOIN sizes ON TRIM(hierarchy.SRC_ORIG_ITEM_NR) = sizes.SRC_ORIG_ITEM_NR
LEFT JOIN shelflife ON TRIM(hierarchy.SRC_ORIG_ITEM_NR) = shelflife.SRC_ORIG_ITEM_NR
LEFT JOIN UAPC.DATA_SHARED_LDL.P_LEW_CORE_T_BRAND brand ON wawi_cte.client_id = brand.client_id AND wawi_cte.BRAND_NAME = brand.BRAND_NAME
LEFT JOIN uapc.data_shared_ldl.P_LEW_MART_LEAD_V_DIM_BRAND_TYPE brand_type_table ON wawi_cte.BRAND_TYPE_CD = brand_type_table.brand_type_cd
WHERE hierarchy.client_id = {{client_id}}
