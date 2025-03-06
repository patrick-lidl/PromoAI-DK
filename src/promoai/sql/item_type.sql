select hierarchy.SRC_ORIG_ITEM_NR,
    BUYING_LIST_TYPE_DESC,
    to_char(DAT_REC_START) as DAT_REC_START,
    to_char(
        least(
            DAT_REC_END,
            COALESCE(LAST_BUYING_PRICE_DATE, DAT_REC_END)
        )
    ) as DAT_REC_END,
    UNITSIZE,
    ITEM_SHORT_DESC_1,
    (
        case
            when BUYER_NAME = 'Food Aktionen' then 1
            else 0
        end
    ) as FOOD_THEMEN
from UAPC.DATA_SHARED_LDL.P_LEW_CORE_AC_V_WAWI_ITM_ITEM wawi
    inner join {{"MAX_TABLE_HIERARCHY"|expand_table_name}} hierarchy on wawi.item_sid = hierarchy.item_sid
    inner join (
        select ITEM_SID,
            max(DAT_VALID_UNTIL) as LAST_BUYING_PRICE_DATE
        from UAPC.DATA_SHARED_LDL.P_LEW_CORE_T_WAWI_ITM_SUP_WH_BUYING_PRICE
        where client_id = 27
        group by ITEM_SID
    ) buying_prices on wawi.item_sid = buying_prices.item_sid
where DAT_REC_END >= '2015-01-01'
    and not upper(BUYING_LIST_TYPE_DESC) like '%DUMMY%'
    and client_id = {{client_id}}
