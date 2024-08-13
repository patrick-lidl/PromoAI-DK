/* Take all data
 Price 0.01 means that it was sent back to warehouse
 */
select *
from {{"SALES_TABLE_SRC_ORIG"|expand_table_name}}
where DATE >= '{{first_date_in_scope}}'
    and DATE < '{{train_date|add_days(7)}}'
    and PRICE > 0.01
