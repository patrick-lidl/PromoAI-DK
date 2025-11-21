WITH MAX_TABLE_HIERARCHY as(
    select distinct trim(hierarchy.SRC_ORIG_ITEM_NR) as SRC_ORIG_ITEM_NR,
        hierarchy.ITEM_SID
    from UAPC.DATA_SHARED_LDL.P_LEW_BIL_V_ITEM_HIERARCHY as hierarchy
        inner join (
            select trim(hierarchy.SRC_ORIG_ITEM_NR) as SRC_ORIG_ITEM_NR,
                max(SRC_DAT_VALID_FROM) as SRC_DAT_VALID_FROM
            from UAPC.DATA_SHARED_LDL.P_LEW_BIL_V_ITEM_HIERARCHY as hierarchy
            where client_id = '{{client_id}}'
            group by all
        ) as max_date on max_date.SRC_ORIG_ITEM_NR = trim(hierarchy.SRC_ORIG_ITEM_NR)
        and max_date.SRC_DAT_VALID_FROM = hierarchy.SRC_DAT_VALID_FROM
    where client_id = '{{client_id}}'
),
currency_table as(
    select dat_valid_from,
        currency_nr,
        CURRENCY_ISO_CD,
        last_value(rate_currency_exchange ignore nulls) over (
            partition by CURRENCY_NR
            order by DAT_VALID_FROM rows between unbounded preceding and CURRENT ROW
        ) as rate_currency_exchange
    from (
            select shell.*,
                data.rate_currency_exchange
            from (
                    select DAT_VALID_FROM,
                        CURRENCY_NR,
                        CURRENCY_ISO_CD
                    from (
                            select distinct DAT_VALID_FROM,
                                1 as key
                            from UAPC.DATA_SHARED_LDL.P_LEW_CORE_T_WAWI_ITM_SUP_WH_BUYING_PRICE
                            where client_id = '{{client_id}}'
                        ) all_dates
                        inner join (
                            select distinct currency_nr,
                                currency_iso_cd,
                                1 as key
                            from UAPC.DATA_SHARED_LDL.P_LEW_CORE_T_WAWI_REF_WAWI_CURRENCY_RATE
                            where client_id = '{{client_id}}'
                        ) currencies on all_dates.key = currencies.key
                ) shell
                left join UAPC.DATA_SHARED_LDL.P_LEW_CORE_T_WAWI_REF_WAWI_CURRENCY_RATE as data on shell.dat_valid_from = data.dat_valid_from
                and shell.currency_nr = data.currency_nr
                and data.client_id = '{{client_id}}'
            order by CURRENCY_NR,
                DAT_VALID_FROM
        )
),
BUYING_PRICES as(
    select distinct to_char(buying_table.ITEM_SID) as ITEM_SID,
        CURRENCY_ISO_CD as BUYING_CURRENCY,
        RATE_CURRENCY_EXCHANGE,
        (
            case
                when BUYING_CURRENCY = '{{currency}}' then PRICE_BUYING
                else PRICE_BUYING / RATE_CURRENCY_EXCHANGE
            end
        ) as PRICE_BUYING,
        PRICE_BUYING as PRICE_BUYING_ORIGINAL_CURRENCY,
        buying_table.DAT_VALID_FROM,
        DAT_VALID_UNTIL,
        supplier_search_name as SUPPLIER
    from UAPC.DATA_SHARED_LDL.P_LEW_CORE_T_WAWI_ITM_SUP_WH_BUYING_PRICE as buying_table
        left join (
            select sup_sid,
                FIRST_VALUE(supplier_search_name) OVER (
                    PARTITION BY sup_sid
                    ORDER BY DAT_REC_END DESC NULLS LAST
                ) AS supplier_search_name
            from UAPC.DATA_SHARED_LDL.P_LEW_CORE_T_WAWI_SUP_SUPPLIER
            where client_id = '{{client_id}}' qualify ROW_NUMBER() OVER (
                    PARTITION BY sup_sid
                    ORDER BY DAT_REC_END DESC NULLS LAST
                ) = 1
        ) as supplier on buying_table.sup_sid = supplier.sup_sid
        and buying_table.client_id = '{{client_id}}'
        left join currency_table on buying_table.currency_nr = currency_table.CURRENCY_NR
        and buying_table.DAT_VALID_FROM = currency_table.DAT_VALID_FROM
    where DAT_VALID_UNTIL > '2013-12-31'
        and buying_table.client_id = '{{client_id}}'
),
DEFAULT_PRICES as(
    select PRICE_RETAIL as PRICE,
        to_char(ITEM_SID) as ITEM_SID,
        to_char(DAT_VALID_FROM) as DATE_FROM,
        to_char(DAT_VALID_UNTIL) as DATE_UNTIL
    from UAPC.DATA_SHARED_LDL.P_LEW_CORE_T_WAWI_ITM_PRICE
    where DAT_VALID_UNTIL > '2016-03-31'
        and PRICEGROUP_ID = 10000
        and client_id = '{{client_id}}'
),
LATEST_BUYING_PRICES as (
    select ITEM_SID,
        BUYING_CURRENCY,
        PRICE_BUYING,
        PRICE_BUYING_ORIGINAL_CURRENCY,
        SUPPLIER,
        DAT_VALID_UNTIL
    from (
            select *,
                row_number() over (
                    partition by ITEM_SID
                    order by DAT_VALID_FROM desc
                ) as rn
            from BUYING_PRICES
        )
    where rn = 1
),
LATEST_DEFAULT_PRICES as (
    select ITEM_SID,
        PRICE
    from (
            select *,
                row_number() over (
                    partition by ITEM_SID
                    order by DATE_FROM desc
                ) as rn
            from DEFAULT_PRICES
        )
    where rn = 1
)
select max_table_hierarchy.SRC_ORIG_ITEM_NR,
    max(lbp.BUYING_CURRENCY) as BUYING_CURRENCY,
    avg(cast(lbp.PRICE_BUYING as float)) as PRICE_BUYING,
    avg(
        cast(lbp.PRICE_BUYING_ORIGINAL_CURRENCY as float)
    ) as PRICE_BUYING_ORIGINAL_CURRENCY,
    max(lbp.SUPPLIER) as SUPPLIER,
    max(lbp.DAT_VALID_UNTIL) as DAT_VALID_UNTIL,
    avg(cast(ldp.PRICE as float)) as PRICE
from MAX_TABLE_HIERARCHY as max_table_hierarchy
    left join LATEST_BUYING_PRICES lbp on max_table_hierarchy.ITEM_SID = lbp.ITEM_SID
    left join LATEST_DEFAULT_PRICES ldp on max_table_hierarchy.ITEM_SID = ldp.ITEM_SID
where (
        lbp.ITEM_SID is not null
        or ldp.ITEM_SID is not null
    )
    and (
        ldp.PRICE is null
        or ldp.PRICE > 0.01
    )
group by max_table_hierarchy.SRC_ORIG_ITEM_NR
