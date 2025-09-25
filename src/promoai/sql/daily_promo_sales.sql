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
select sales.DATE, CAST(SUM(sales.PURCHASES) AS DOUBLE) AS PURCHASES, sales.STORE_ID, item_info.SRC_ORIG_ITEM_NR
from (
        select DAT_FORMDATE as DATE,
        DATE_TRUNC('WEEK', DAT_FORMDATE) AS WEEK,
            QTY_WEIGHT_EJR_ASIS + QTY_PIECE_EJR_ASIS + QTY_RETURN_EJR_ASIS as PURCHASES,
            ITEM_ID,
            STORE_ID
        from UAPC.DATA_SHARED_LDL.p_lew_mart_msi_v_agg_store_day_item_ejr_asis sales
        where CURRENCY_ISO_CD = '{{currency}}'
            and DAT_FORMDATE < '{{train_date|add_days(7)}}'
            and discount_id = -1
            and client_id = {{client_id}}
    ) sales
    inner join (
        select item_info.*,
            MAX_TABLE_HIERARCHY.item_sid
        from {{"ITEM_INFO"|expand_table_name}} item_info
            inner join MAX_TABLE_HIERARCHY using (SRC_ORIG_ITEM_NR)
    ) item_info on item_info.ITEM_SID = sales.ITEM_ID
    inner join (
        select SRC_ORIG_ITEM_NR,
            START_DAY,
            END_DAY,
            DATE
        from {{"APT_PROMO_EXTRACT"|expand_table_name}}
            where DATE < '{{train_date|add_days(7)}}'
    ) apt on item_info.SRC_ORIG_ITEM_NR = apt.SRC_ORIG_ITEM_NR
    and apt.DATE = sales.WEEK
where sales.DATE >= item_info.DAT_REC_START
    and sales.DATE <= item_info.DAT_REC_END
group by all;
