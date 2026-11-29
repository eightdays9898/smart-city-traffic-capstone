select count(*) as total_records from traffic_data;

select * from traffic_data limit 5;

--task 1.2
select strftime('%Y',date_time) as year, sum(traffic_volume) as total_traffic_volume from traffic_data
	where strftime('%Y',date_time) between '2012' and '2017'
group by strftime('%Y',date_time)
order by year;

with annual_traffic as (
	select strftime('%Y',date_time) as traffic_year, sum(traffic_volume) as total_volume from traffic_data
		where strftime('%Y', date_time) between '2012' and '2017'
	group by strftime('%Y', date_time))
select traffic_year, total_volume, total_volume -lag(total_volume) over (order by traffic_year) as yoy_change,
	round(100.0*(total_volume - lag(total_volume) over (order by traffic_year)) /  nullif(lag(total_volume) over (order by traffic_year),0),2) as yoy_percentage_change
from annual_traffic
order by traffic_year;

select strftime('%Y', date_time) as traffic_year,
	count(*) as records,
	round(avg(traffic_volume),2) as average_hourly_traffic from traffic_data
	where strftime('%Y', date_time) between '2012' and '2017'
group by traffic_year
order by traffic_year;

--task 1.3
select strftime('%Y', date_time) as new_year, 
	round(avg(temp),2) as average_tempaerature,
	round(avg(traffic_volume),2) as average_traffic_volume
from traffic_data where strftime('%Y',date_time) in ('2015','2016','2017') and strftime('%m-%d',date_time) = '01-01' and temp >0
group by new_year
order by new_year;

select date(date_time) as labour_day, 
	round(avg(temp),2) as average_tempaerature,
	round(avg(traffic_volume),2) as average_traffic_volume
from traffic_data where date(date_time) in ('2015-09-07','2016-09-05','2017-09-04') and temp >0
group by date(date_time)
order by labour_day;
