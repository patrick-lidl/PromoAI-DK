with MAX_TABLE_HIERARCHY as (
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
)
select max(DUR_SHELFLIFE_DAY_STORE) as STORE_SHELFLIFE,
    SRC_ORIG_ITEM_NR
from UAPC.DATA_SHARED_LDL.P_LEW_BIL_V_ITEM_SHELFLIFE data
    inner join max_table_hierarchy using(ITEM_SID)
where DUR_SHELFLIFE_DAY_STORE is not null
and client_id = {{client_id}}
group by all
