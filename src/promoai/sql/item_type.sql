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
select hierarchy.SRC_ORIG_ITEM_NR,
    BUYING_LIST_TYPE_DESC,
    to_char(DAT_REC_START) as DAT_REC_START,
    to_char(DAT_REC_END) as DAT_REC_END,
    UNITSIZE,
    ITEM_SHORT_DESC_1,
    BUYER_NAME,
    (
        case
            when BUYER_NAME = 'Food Aktionen' then 1
            else 0
        end
    ) as FOOD_THEMEN
from UAPC.DATA_SHARED_LDL.P_LEW_CORE_AC_V_WAWI_ITM_ITEM wawi
    inner join MAX_TABLE_HIERARCHY hierarchy on wawi.item_sid = hierarchy.item_sid
    inner join (
        select ITEM_SID,
            max(DAT_VALID_UNTIL) as LAST_BUYING_PRICE_DATE
        from UAPC.DATA_SHARED_LDL.P_LEW_CORE_T_WAWI_ITM_SUP_WH_BUYING_PRICE
        where client_id = {{client_id}}
        group by ITEM_SID
    ) buying_prices on wawi.item_sid = buying_prices.item_sid
where DAT_REC_END >= '2015-01-01'
    and not upper(BUYING_LIST_TYPE_DESC) like '%DUMMY%'
    and client_id = {{client_id}}
    and ((DAT_REC_END < LAST_BUYING_PRICE_DATE) or DAT_REC_END >= '2050-01-01')
