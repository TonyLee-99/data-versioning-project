select
    region,
    gender,
    age,
    height,
    weight,
    candj,
    snatch,
    deadlift,
    backsq,
    eat,
    background,
    experience,
    schedule,
    howlong,
    total_lift,
    case
        when age between 18 and 24 then '18-24'
        when age between 25 and 29 then '25-29'
        when age between 30 and 34 then '30-34'
        when age between 35 and 39 then '35-39'
        else '40+'
    end as age_band
from {{ ref('athletes_v2') }}
