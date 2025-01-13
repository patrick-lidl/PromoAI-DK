select max(DUR_SHELFLIFE_DAY_STORE) as STORE_SHELFLIFE,
    SRC_ORIG_ITEM_NR
from UAPC.DATA_SHARED_LDL.P_LEW_BIL_V_ITEM_SHELFLIFE data
    inner join {{"MAX_TABLE_HIERARCHY"|expand_table_name}} as max_table_hierarchy on max_table_hierarchy.ITEM_SID = data.ITEM_SID
where DUR_SHELFLIFE_DAY_STORE is not null
and client_id = {{client_id}}
group by all
