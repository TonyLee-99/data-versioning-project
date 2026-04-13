select
    region,
    count(*) as athlete_count,
    round(avg(total_lift), 2) as avg_total_lift,
    round(median(total_lift), 2) as median_total_lift
from {{ ref('stg_athletes_v2') }}
group by 1
having count(*) >= 300
order by avg_total_lift desc, athlete_count desc
