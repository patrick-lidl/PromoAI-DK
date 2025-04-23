/*
 Create a mapping table from ITEM_SID to SRC_ORIG_ITEM_NR
 */
/*
 The reason that we are using trim throughoutout the code is that we have bugs in the data.
 Sometimes the SRC_ORIG_ITEM_NR is "      12345" (with spaces) instead of "12345"
 */
CREATE OR REPLACE VIEW {{"MAX_TABLE_HIERARCHY"|expand_table_name}} as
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
    and max_date.SRC_DAT_VALID_FROM = hierarchy.SRC_DAT_VALID_FROM;
    where client_id = {{client_id}}

/*
 Create a table of case factor by ITEM_SID. We take max since in some cases we have several factors,
 it is still unclear why.
 TODO: understand why and create a better logic than max
 */
CREATE OR REPLACE VIEW {{"SIZES"|expand_table_name}} as
select max(CASE_FACTOR_EURO) as CASE_FACTOR_EURO,
    max(CASE_SIZE_DEC) as CASE_SIZE_DEC,
    max_table_hierarchy.SRC_ORIG_ITEM_NR
from UAPC.DATA_SHARED_LDL.P_LEW_CORE_T_WAWI_ITM_ITEM_WH
    inner join {{"MAX_TABLE_HIERARCHY"|expand_table_name}} max_table_hierarchy on max_table_hierarchy.item_sid = P_LEW_CORE_T_WAWI_ITM_ITEM_WH.item_sid
where DAT_REC_END = '9999-12-31' -- this means only taking the ones in effect
    and client_id = {{client_id}}
group by max_table_hierarchy.SRC_ORIG_ITEM_NR;


create or replace view {{"VAT"|expand_table_name}} as
select ITEM_ID as ITEM_SID,
    (PCT_VAT / 100) as PCT_VAT,
    -- we divide by 100 since it is in percent
    VAL_DEPOSIT
from UAPC.DATA_SHARED_LDL.P_LEW_MART_MSI_AC_V_ITM_ITEM vat_data
    inner join UAPC.DATA_SHARED_LDL.P_LEW_CORE_T_WAWI_REF_VAT reference on vat_data.vat_id = reference.VAT_ID
where vat_data.client_id = {{client_id}}
    and reference.client_id = {{client_id}};


create or replace view {{"LOCAL_NAME"|expand_table_name}} as (
    select ITEM_NAME_LOCAL,
        SRC_ORIG_ITEM_NR,
        BRAND_TYPE,
        BRAND
    from (
        select MAIN_ITEM_NAME_{{country_code_2_char}} as ITEM_NAME_LOCAL,
            MAIN_ITEM_NR as SRC_ORIG_ITEM_NR,
            BRAND_TYPE_DESCR as BRAND_TYPE,
            BRAND_NAME as BRAND,
            ROW_NUMBER() OVER(
            PARTITION BY MAIN_ITEM_NR
            ORDER BY MAIN_ITEM_CREATION_DT DESC
            ) as ROW_NR
        from UAPC.DATA_SHARED_LDL.P_LEW_BIL_T_DIM_MAIN_ITEM
        where client_id = {{client_id}}
        )
    where ROW_NR = 1
    );

/* Takes all info we need from P_LEW_BIL_V_ITEM_HIERARCHY
 on SRC_ORIG_ITEM_NR level. In most cases all ITEM_SID belonging to one SRC_ORIG_ITEM_NR
 so just taking first is pragmatic solution*/
CREATE OR REPLACE VIEW {{"HIERARCHY_UNIQUE"|expand_table_name}} as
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
    FIRST_VALUE(
        COALESCE(local_name.ITEM_NAME_LOCAL, hierarchy.ITEM_NAME)
    ) OVER (
        PARTITION BY trim(hierarchy.SRC_ORIG_ITEM_NR)
        ORDER BY hierarchy.ITEM_SID
    ) as ITEM_NAME,
    FIRST_VALUE(local_name.BRAND_TYPE) OVER (
        PARTITION BY trim(hierarchy.SRC_ORIG_ITEM_NR)
        ORDER BY hierarchy.ITEM_SID
    ) as BRAND_TYPE,
    FIRST_VALUE(local_name.BRAND) OVER (
        PARTITION BY trim(hierarchy.SRC_ORIG_ITEM_NR)
        ORDER BY hierarchy.ITEM_SID
    ) as BRAND,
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
    FIRST_VALUE(deposit.PACKAGETYPE_DESC) OVER (
        PARTITION BY trim(hierarchy.SRC_ORIG_ITEM_NR)
        ORDER BY hierarchy.ITEM_SID
    ) as PACKAGE,
from (
        select * exclude SUB_ITEM_GRP_NAME,
            (
                case
                    when SRC_ITEMGRP_INT_CD = 70 then (
                        case
                            when SRC_SUBITEMGRP_CD >= 300 then 'HARTWARE'
                            else 'TEXTIL'
                        end
                    )
                    else SUB_ITEM_GRP_NAME
                end
            ) as SUB_ITEM_GRP_NAME
        from UAPC.DATA_SHARED_LDL.P_LEW_BIL_V_ITEM_HIERARCHY
        where client_id = {{client_id}}
    ) as hierarchy
    inner join {{"MAX_TABLE_HIERARCHY"|expand_table_name}} max_table_hierarchy on max_table_hierarchy.item_sid = hierarchy.item_sid
    left join {{"VAT"|expand_table_name}} vat on max_table_hierarchy.item_sid = vat.item_sid
    left join UAPC.DATA_SHARED_LDL.P_LEW_CORE_T_WAWI_ITM_ITEM deposit on max_table_hierarchy.item_sid = deposit.item_sid
    left join {{"SIZES"|expand_table_name}} sizes on trim(hierarchy.SRC_ORIG_ITEM_NR) = sizes.SRC_ORIG_ITEM_NR
    left join {{"LOCAL_NAME"|expand_table_name}} local_name on trim(hierarchy.SRC_ORIG_ITEM_NR) = local_name.SRC_ORIG_ITEM_NR
where hierarchy.client_id = {{client_id}};
