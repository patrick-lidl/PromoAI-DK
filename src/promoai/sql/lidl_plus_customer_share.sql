-- Lidl Plus Customer Count Information
-- Query the share of LP customers on a year-week level
SELECT
    YEAROFWEEKISO(rh.receipt_dt) as YEAR
    ,WEEKISO(rh.receipt_dt) as WEEK
    ,COUNT_IF(lidlplus_customer_cd IS NOT NULL)::int AS LP_CUSTOMERS
    ,COUNT(*)::int AS TOTAL_CUSTOMERS
    ,(LP_CUSTOMERS / TOTAL_CUSTOMERS * 100)::float as LP_CUSTOMER_SHARE
FROM
    UAPC.DATA_SHARED_LDL.P_LEW_CORE_T_POS_RECEIPTHEADER rh
WHERE
    rh.client_id = {{client_id}}
    and rh.transaction_type_cd = 100 -- valid transactions only
    and rh.receipt_dt >= '{{first_lidl_plus_date_in_scope}}'
    and rh.receipt_dt < '{{train_date|add_days(7)}}'
GROUP BY ALL
