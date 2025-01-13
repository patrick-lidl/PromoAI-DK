CREATE OR REPLACE VIEW {{"CURRENCY_TABLE"|expand_table_name}} as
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
                        where client_id = {{client_id}}
                    ) all_dates
                    inner join (
                        select distinct currency_nr,
                            currency_iso_cd,
                            1 as key
                        from UAPC.DATA_SHARED_LDL.P_LEW_CORE_T_WAWI_REF_WAWI_CURRENCY_RATE
                        where client_id = {{client_id}}
                    ) currencies on all_dates.key = currencies.key
            ) shell
            left join UAPC.DATA_SHARED_LDL.P_LEW_CORE_T_WAWI_REF_WAWI_CURRENCY_RATE as data on shell.dat_valid_from = data.dat_valid_from
            and shell.currency_nr = data.currency_nr
            and data.client_id = {{client_id}}
        order by CURRENCY_NR,
            DAT_VALID_FROM
    );


/* Asssumes that create_item_info.sql has been run before and created max_table_hierarchy.*/
/*
 Creates a temporary table  that contains buying prices per article, including related
 information such as SUPPLIER and contract validity
 Complexities include:
 * Need to account for missing data on weekends
 * Currency conversion
 */
CREATE OR REPLACE VIEW {{"BUYING_PRICES"|expand_table_name}} as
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
            MIN(supplier_search_name) AS supplier_search_name
        from UAPC.DATA_SHARED_LDL.P_LEW_CORE_T_WAWI_SUP_SUPPLIER
        where client_id = {{client_id}}
        group by sup_sid
    ) as supplier on buying_table.sup_sid = supplier.sup_sid
    and buying_table.client_id = {{client_id}}
    left join {{"CURRENCY_TABLE"|expand_table_name}} as currency_table on buying_table.currency_nr = currency_table.CURRENCY_NR
    and buying_table.DAT_VALID_FROM = currency_table.DAT_VALID_FROM
where DAT_VALID_UNTIL > '2013-12-31'
    and buying_table.client_id = {{client_id}};


/*
 Creates a temporary table that contains all combinations of data and item, will be needed later
 to fill forward missing data
 */
CREATE OR REPLACE VIEW {{"SHELL"|expand_table_name}} as
select dates.date,
    items.item_sid
from (
        select distinct DAT_FORMDATE as DATE,
            1 as key
        FROM UAPC.DATA_SHARED_LDL.p_lew_mart_msi_ac_v_agg_wh_day_item_ejr_asis
        where DAT_FORMDATE > '2013-12-31'
            and client_id = {{client_id}}
    ) as dates
    inner join (
        select distinct item_sid,
            1 as key
        from {{"BUYING_PRICES"|expand_table_name}}
    ) as items on dates.key = items.key;


/*
 Here we fill the shell with all dates and articles, with the data we have from buying prices. Most entries will have
 missing buying prices. This is because we only have an entry in buying prices where a buying price changed.
 */
CREATE OR REPLACE VIEW {{"SHELL_WITH_BUYING_PRICES"|expand_table_name}} as
select shell.*,
    buying_prices.BUYING_CURRENCY,
    buying_prices.PRICE_BUYING,
    buying_prices.PRICE_BUYING_ORIGINAL_CURRENCY,
    buying_prices.SUPPLIER,
    buying_prices.DAT_VALID_UNTIL
from {{"SHELL"|expand_table_name}} as shell
    left join {{"BUYING_PRICES"|expand_table_name}} as buying_prices on shell.DATE = buying_prices.DAT_VALID_FROM
    and shell.ITEM_SID = buying_prices.ITEM_SID
order by shell.item_sid,
    shell.date;


/*
 Now we take the shell that have buying prices only when they were updated and do a forward fill, so for all
 date and article combinations we have the latest buying price for that article

 The following is a fill forward by ITEM_SID:
 last_value(BUYING_CURRENCY ignore nulls) over (
 partition by ITEM_SID
 order by DATE rows between unbounded preceding and CURRENT ROW
 )

 */
CREATE OR REPLACE VIEW {{"SHELL_WITH_BUYING_PRICES_IMPUTED"|expand_table_name}} as
select item_sid,
    date,
    last_value(BUYING_CURRENCY ignore nulls) over (
        partition by ITEM_SID
        order by DATE rows between unbounded preceding and CURRENT ROW
    ) as BUYING_CURRENCY,
    last_value(PRICE_BUYING ignore nulls) over (
        partition by ITEM_SID
        order by DATE rows between unbounded preceding and CURRENT ROW
    ) as PRICE_BUYING,
    last_value(PRICE_BUYING_ORIGINAL_CURRENCY ignore nulls) over (
        partition by ITEM_SID
        order by DATE rows between unbounded preceding and CURRENT ROW
    ) as PRICE_BUYING_ORIGINAL_CURRENCY,
    last_value(SUPPLIER ignore nulls) over (
        partition by ITEM_SID
        order by DATE rows between unbounded preceding and CURRENT ROW
    ) as SUPPLIER,
    last_value(DAT_VALID_UNTIL ignore nulls) over (
        partition by ITEM_SID
        order by DATE rows between unbounded preceding and CURRENT ROW
    ) as DAT_VALID_UNTIL
from {{"SHELL_WITH_BUYING_PRICES"|expand_table_name}};


/*
 PRICEGROUP_ID 10000 is the default price group
 */
CREATE OR REPLACE VIEW {{"DEFAULT_PRICES"|expand_table_name}} as
select PRICE_RETAIL as PRICE,
    to_char(ITEM_SID) as ITEM_SID,
    to_char(DAT_VALID_FROM) as DATE_FROM,
    to_char(DAT_VALID_UNTIL) as DATE_UNTIL
from UAPC.DATA_SHARED_LDL.P_LEW_CORE_T_WAWI_ITM_PRICE
where DAT_VALID_UNTIL > '2016-03-31'
    and PRICEGROUP_ID = 10000
    and client_id = {{client_id}};


/*
 Create sales table with purhcases and turnover
 */
CREATE OR REPLACE VIEW {{"SALES_TABLE"|expand_table_name}} as
SELECT cast(
        sum(
            QTY_WEIGHT_EJR_ASIS + QTY_PIECE_EJR_ASIS + QTY_RETURN_EJR_ASIS
        ) as float
    ) as PURCHASES,
    cast(
        sum(VAL_RTL_NET_EJR_ASIS + VAL_RETURN_NET_EJR_ASIS) as float
    ) as TURNOVER,
    DAT_FORMDATE as DATE,
    to_char(ITEM_ID) as ITEM_SID
FROM UAPC.DATA_SHARED_LDL.p_lew_mart_msi_ac_v_agg_wh_day_item_ejr_asis
where CURRENCY_ISO_CD = '{{currency}}'
    and DAT_FORMDATE > '2016-03-31'
    and discount_id = -1
    and client_id = {{client_id}}
group by ITEM_SID,
    DATE;


/*
 Add default prices to sales table
 */
CREATE OR REPLACE VIEW {{"SALES_TABLE_WITH_PRICE"|expand_table_name}} as
select sales_table.*,
    prices.PRICE
from {{"SALES_TABLE"|expand_table_name}} as sales_table
    left join (
        select sales_table.DATE,
            sales_table.ITEM_SID,
            default_prices.PRICE
        from {{"SALES_TABLE"|expand_table_name}} as sales_table
            left join {{"DEFAULT_PRICES"|expand_table_name}} as default_prices on sales_table.item_sid = default_prices.item_sid
        where sales_table.DATE >= default_prices.DATE_FROM
            and sales_table.DATE <= default_prices.DATE_UNTIL
    ) as prices on sales_table.DATE = prices.DATE
    and sales_table.ITEM_SID = prices.ITEM_SID;


/*
 Add buying price to sales table
 */
CREATE OR REPLACE VIEW {{"FULL_SALES_TABLE"|expand_table_name}} as
select sales_table_with_price.*,
    shell_with_buying_prices_imputed.BUYING_CURRENCY,
    shell_with_buying_prices_imputed.PRICE_BUYING,
    shell_with_buying_prices_imputed.PRICE_BUYING_ORIGINAL_CURRENCY,
    shell_with_buying_prices_imputed.SUPPLIER,
    shell_with_buying_prices_imputed.DAT_VALID_UNTIL
from {{"SALES_TABLE_WITH_PRICE"|expand_table_name}} as sales_table_with_price
    left join {{"SHELL_WITH_BUYING_PRICES_IMPUTED"|expand_table_name}} as shell_with_buying_prices_imputed on sales_table_with_price.item_sid = shell_with_buying_prices_imputed.item_sid
    and sales_table_with_price.date = shell_with_buying_prices_imputed.date;


/*
 Takes sales table (on ITEM_SID level) and join son SRC_ORIG_ITEM_NR data. For turnover and purchases we save
 original value since can and should just be summed. For other variables such as BUYING_PRICE and CURRENCY
 that mostly should be same (and mostly are) we take the first value.
 */
CREATE OR REPLACE VIEW {{"SRC_TABLE_PRE_AGG"|expand_table_name}} as
select full_sales_table.TURNOVER as TURNOVER,
    full_sales_table.PURCHASES as PURCHASES,
    full_sales_table.DATE as DATE,
    max_table_hierarchy.SRC_ORIG_ITEM_NR as SRC_ORIG_ITEM_NR,
    FIRST_VALUE(BUYING_CURRENCY) OVER (
        PARTITION BY max_table_hierarchy.SRC_ORIG_ITEM_NR,
        full_sales_table.DATE
        ORDER BY PRICE_BUYING DESC
    ) as BUYING_CURRENCY,
    FIRST_VALUE(PRICE_BUYING) OVER (
        PARTITION BY max_table_hierarchy.SRC_ORIG_ITEM_NR,
        full_sales_table.DATE
        ORDER BY PRICE_BUYING DESC
    ) as PRICE_BUYING,
    FIRST_VALUE(PRICE_BUYING_ORIGINAL_CURRENCY) OVER (
        PARTITION BY max_table_hierarchy.SRC_ORIG_ITEM_NR,
        full_sales_table.DATE
        ORDER BY PRICE_BUYING DESC
    ) as PRICE_BUYING_ORIGINAL_CURRENCY,
    FIRST_VALUE(SUPPLIER) OVER (
        PARTITION BY max_table_hierarchy.SRC_ORIG_ITEM_NR,
        full_sales_table.DATE
        ORDER BY PRICE_BUYING DESC
    ) as SUPPLIER,
    FIRST_VALUE(DAT_VALID_UNTIL) OVER (
        PARTITION BY max_table_hierarchy.SRC_ORIG_ITEM_NR,
        full_sales_table.DATE
        ORDER BY PRICE_BUYING DESC
    ) as DAT_VALID_UNTIL,
    FIRST_VALUE(PRICE) OVER (
        PARTITION BY max_table_hierarchy.SRC_ORIG_ITEM_NR,
        full_sales_table.DATE
        ORDER BY PRICE_BUYING DESC
    ) as PRICE
from {{"FULL_SALES_TABLE"|expand_table_name}} as full_sales_table
    inner join {{"MAX_TABLE_HIERARCHY"|expand_table_name}} as max_table_hierarchy on max_table_hierarchy.ITEM_SID = full_sales_table.ITEM_SID;


/*
 Now we aggregate everything to SRC_ORIG_ITEM_NR level. The reason we group on e.g. PRICE_BUYING is that
 it is unique since we did a FIRST_VALUE in src_table_pre_agg
 */
CREATE OR REPLACE VIEW {{"SALES_TABLE_SRC_ORIG"|expand_table_name}} as
select sales.*
from (
        select sum(TURNOVER) as TURNOVER,
            sum(PURCHASES) as PURCHASES,
            DATE,
            SRC_ORIG_ITEM_NR,
            BUYING_CURRENCY,
            cast (PRICE_BUYING as float) as PRICE_BUYING,
            cast (PRICE_BUYING_ORIGINAL_CURRENCY as float) as PRICE_BUYING_ORIGINAL_CURRENCY,
            cast (PRICE as float) as PRICE,
            SUPPLIER,
            DAT_VALID_UNTIL
        from {{"SRC_TABLE_PRE_AGG"|expand_table_name}} sales
        group by DATE,
            SRC_ORIG_ITEM_NR,
            BUYING_CURRENCY,
            PRICE_BUYING,
            PRICE_BUYING_ORIGINAL_CURRENCY,
            SUPPLIER,
            DAT_VALID_UNTIL,
            PRICE
    ) sales
    inner join {{"HIERARCHY_UNIQUE"|expand_table_name}} items on items.SRC_ORIG_ITEM_NR = sales.SRC_ORIG_ITEM_NR
where sales.DATE >= '2014-12-31';
