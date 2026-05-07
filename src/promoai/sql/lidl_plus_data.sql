with MAX_TABLE_HIERARCHY as (
    select distinct trim(hierarchy.SRC_ORIG_ITEM_NR) as SRC_ORIG_ITEM_NR,
        hierarchy.ITEM_SID
    from UAPC.DATA_SHARED_LDL.P_LEW_BIL_V_ITEM_HIERARCHY as hierarchy
        inner join (
            select trim(hierarchy.SRC_ORIG_ITEM_NR) as SRC_ORIG_ITEM_NR,
                max(SRC_DAT_VALID_FROM) as SRC_DAT_VALID_FROM
            from UAPC.DATA_SHARED_LDL.P_LEW_BIL_V_ITEM_HIERARCHY as hierarchy
            where client_id = {{client_id}}
            group by all
        ) as max_date on max_date.SRC_ORIG_ITEM_NR = trim(hierarchy.SRC_ORIG_ITEM_NR)
        and max_date.SRC_DAT_VALID_FROM = hierarchy.SRC_DAT_VALID_FROM
    where client_id = {{client_id}}
),
vat_by_item_sid as(
    select ITEM_ID as ITEM_SID,
        (PCT_VAT / 100) as PCT_VAT,
        -- we divide by 100 since it is in percent
        VAL_DEPOSIT
    from UAPC.DATA_SHARED_LDL.P_LEW_MART_MSI_AC_V_ITM_ITEM vat_data
        inner join UAPC.DATA_SHARED_LDL.P_LEW_CORE_T_WAWI_REF_VAT reference on vat_data.vat_id = reference.VAT_ID
    where vat_data.client_id = {{client_id}}
        and reference.client_id = {{client_id}}
),
vat as(
    select trim(hierarchy.SRC_ORIG_ITEM_NR) as SRC_ORIG_ITEM_NR,
        avg(vat_by_item_sid.PCT_VAT) as VAT,
        -- average VAT across all ITEM_SIDs for this SRC_ORIG_ITEM_NR
        avg(vat_by_item_sid.VAL_DEPOSIT) as VAL_DEPOSIT
    from MAX_TABLE_HIERARCHY hierarchy
        left join vat_by_item_sid on hierarchy.ITEM_SID = vat_by_item_sid.ITEM_SID
    group by trim(hierarchy.SRC_ORIG_ITEM_NR)
) -- Lidl Plus info
-- Automated Coupon	goes out to segment, e.g. customer journey, students
-- Coupon Plus Prize Goal 1-3 you get when you have done some shopping and you get 1 article as gift
-- Coupon Plus Prize Goal 4	you get 40 SEK
-- Goodwill Coupon is money you get from customer servic
-- IYU Guest Prize could be staff discount
-- LP Offer is callled "erbjudande" in Swedish
-- Segmented Coupon	are weekly coupons similar to automated?
-- Standard Coupon is normal coupons to everyone
select (turnover + discount) / (
        1 + coalesce(
            VAT,
            CASE
                WHEN DATE > '2026-03-31' THEN 0.06
                ELSE 0.12
            END
        )
    ) as TURNOVER_LIDL_PLUS,
    discount / (
        1 + coalesce(
            VAT,
            CASE
                WHEN DATE > '2026-03-31' THEN 0.06
                ELSE 0.12
            END
        )
    ) as PV_LIDL_PLUS,
    LIDL_PLUS_DISCOUNT_USES,
    to_char(cast(data.SRC_ORIG_ITEM_NR as int)) as SRC_ORIG_ITEM_NR,
    SRC_COUPON_PROMO_NR,
    DATE,
    COUPON_PROMO_TYPE_DESCR as LIDL_PLUS_CATEGORY,
    DISCOUNT_DESCR,
    -- name is TICKET TEST in Lidl Plus team system
    COUPON_PROMO_BENEFIT_TXT
from (
        select cast(sum(discount_base_val) as float) as turnover,
            cast(sum(discount_val) as float) as discount,
            cast(sum(discount_piece_qty) as float) as LIDL_PLUS_DISCOUNT_USES,
            SRC_ORIG_ITEM_NR,
            split_part(receipts.SRC_COUPON_PROMO_NR, '-', -1) as SRC_COUPON_PROMO_NR,
            coalesce(COUPON_PROMO_TYPE_DESCR, 'Scratch/Roulette') as COUPON_PROMO_TYPE_DESCR,
            discount.DISCOUNT_DESCR,
            RECEIPT_DT as DATE,
            COUPON_PROMO_BENEFIT_TXT
        from UAPC.DATA_SHARED_LDL.P_LEW_CORE_T_POS_RECEIPTLINE_COUPON_PROMOTION_DISCOUNT receipts
            left join (
                select distinct FIRST_VALUE(COUPON_PROMO_TYPE_SID) OVER (
                        PARTITION BY trim(SRC_COUPON_PROMO_NR)
                        ORDER BY DWH_VALID_TO DESC
                    ) as COUPON_PROMO_TYPE_SID,
                    FIRST_VALUE(COUPON_PROMO_BENEFIT_TXT) OVER (
                        PARTITION BY trim(SRC_COUPON_PROMO_NR)
                        ORDER BY DWH_VALID_TO DESC
                    ) as COUPON_PROMO_BENEFIT_TXT,
                    SRC_COUPON_PROMO_NR
                from UAPC.DATA_SHARED_LDL.P_LEW_CORE_T_COUPON_PROMOTION_HIST
                where client_id = {{client_id}}
            ) promotions on receipts.SRC_COUPON_PROMO_NR = promotions.SRC_COUPON_PROMO_NR
            left join (
                select (
                        case
                            when COUPON_PROMO_TYPE_DESCR in (
                                'Standard Coupon with Stores',
                                'Excluded Segment Coupon'
                            ) then 'Standard Coupon'
                            when COUPON_PROMO_TYPE_DESCR like '%Coupon Plus Prize%' then 'Coupon Plus'
                            when COUPON_PROMO_TYPE_DESCR like '%Guest Prize%' then 'Customer Acquisition'
                            when (COUPON_PROMO_TYPE_DESCR like '%Scratch%')
                            or (COUPON_PROMO_TYPE_DESCR like '%Roulette%') then 'Scratch/Roulette'
                            else COUPON_PROMO_TYPE_DESCR
                        end
                    ) as COUPON_PROMO_TYPE_DESCR,
                    coupon_promo_type_sid
                from UAPC.DATA_SHARED_LDL.P_LEW_CORE_T_REF_COUPON_PROMOTION_TYPE
            ) promotion_type using (coupon_promo_type_sid)
            left join max_table_hierarchy using(ITEM_SID)
            left join UAPC.DATA_SHARED_LDL.P_LEW_CORE_AC_V_POS_DISCOUNT discount using(discount_sid)
        where RECEIPT_DT >= '{{first_lidl_plus_date_in_scope}}'
            and RECEIPT_DT < '{{train_date|add_days(7)}}'
            and discount.client_id = {{client_id}}
            and receipts.client_id = {{client_id}}
        group by all
    ) data
    left join vat using(SRC_ORIG_ITEM_NR)
