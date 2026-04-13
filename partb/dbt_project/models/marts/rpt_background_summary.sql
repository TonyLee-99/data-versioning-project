with exploded as (
    select
        trim(background_item) as background_item,
        total_lift
    from {{ ref('stg_athletes_v2') }},
    unnest(string_split(background, '|')) as t(background_item)
)

select
    background_item as training_background,
    count(*) as mention_count,
    round(avg(total_lift), 2) as avg_total_lift,
    round(median(total_lift), 2) as median_total_lift
from exploded
where background_item is not null
  and background_item <> ''
group by 1
having count(*) >= 500
order by avg_total_lift desc, mention_count desc
