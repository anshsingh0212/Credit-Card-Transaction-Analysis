-- 03_extracts.sql : write clean aggregate CSVs that feed the dashboard
--   (Tableau / Power BI / Streamlit all read these same files)
-- Run with:  psql -d cards -f sql/03_extracts.sql

\copy (SELECT count(*) total_txns, count(DISTINCT cc_num) active_cards, round(sum(amt),2) total_spend, round(avg(amt),2) avg_ticket, sum(is_fraud) fraud_txns, round(100.0*sum(is_fraud)/count(*),3) fraud_rate_pct, round(sum(amt) FILTER (WHERE is_fraud=1),2) fraud_dollars FROM transactions) TO 'outputs/kpis.csv' WITH (FORMAT csv, HEADER true)

\copy (SELECT date_trunc('month',trans_datetime)::date AS ym, round(sum(amt),2) spend, count(*) txns, sum(is_fraud) frauds, round(100.0*sum(is_fraud)/count(*),3) fraud_rate_pct FROM transactions GROUP BY 1 ORDER BY 1) TO 'outputs/monthly_trend.csv' WITH (FORMAT csv, HEADER true)

\copy (SELECT category, count(*) txns, round(sum(amt),2) spend, round(avg(amt),2) avg_ticket, round(100.0*sum(is_fraud)/count(*),3) fraud_rate_pct FROM transactions GROUP BY category ORDER BY spend DESC) TO 'outputs/category_kpis.csv' WITH (FORMAT csv, HEADER true)

\copy (SELECT EXTRACT(HOUR FROM trans_datetime)::int AS hr, count(*) txns, round(100.0*sum(is_fraud)/count(*),3) fraud_rate_pct FROM transactions GROUP BY 1 ORDER BY 1) TO 'outputs/hourly_fraud.csv' WITH (FORMAT csv, HEADER true)

\copy (SELECT state, count(*) txns, round(sum(amt),2) spend, round(100.0*sum(is_fraud)/count(*),3) fraud_rate_pct FROM transactions GROUP BY state ORDER BY spend DESC) TO 'outputs/state_kpis.csv' WITH (FORMAT csv, HEADER true)

\copy (WITH c AS (SELECT customer_id, sum(amt) ls, count(*) n FROM transactions GROUP BY 1), t AS (SELECT *, ntile(4) OVER (ORDER BY ls DESC) q FROM c) SELECT CASE q WHEN 1 THEN 'Platinum' WHEN 2 THEN 'Gold' WHEN 3 THEN 'Silver' ELSE 'Bronze' END segment, count(*) customers, round(avg(ls),2) avg_lifetime_spend, round(avg(n),1) avg_txns FROM t GROUP BY q ORDER BY q) TO 'outputs/segments.csv' WITH (FORMAT csv, HEADER true)

-- Rule engine backtest on the SAME window the ML model is tested on: card baselines
-- come from the earliest 80% of time only, and the rules are scored on the latest 20%.
\copy (WITH cut AS (SELECT to_timestamp(percentile_cont(0.8) WITHIN GROUP (ORDER BY extract(epoch FROM trans_datetime)))::timestamp AS ts FROM transactions), card_stats AS (SELECT cc_num, avg(amt) AS mean_amt, stddev_pop(amt) AS sd_amt FROM transactions, cut WHERE trans_datetime <= cut.ts GROUP BY cc_num), scored AS (SELECT t.trans_datetime, t.is_fraud, ( COALESCE((EXTRACT(EPOCH FROM (t.trans_datetime - lag(t.trans_datetime) OVER (PARTITION BY t.cc_num ORDER BY t.trans_datetime))) < 600)::int, 0) + COALESCE(((t.amt - c.mean_amt) / NULLIF(c.sd_amt,0) > 3)::int, 0) + (EXTRACT(HOUR FROM t.trans_datetime) < 4)::int ) AS rule_risk_score FROM transactions t LEFT JOIN card_stats c USING (cc_num)) SELECT count(*) AS test_txns, sum(is_fraud) AS test_frauds, sum((rule_risk_score >= 2)::int) AS flagged, sum(((rule_risk_score >= 2) AND is_fraud = 1)::int) AS flagged_frauds, round(1.0 * sum(((rule_risk_score >= 2) AND is_fraud = 1)::int) / NULLIF(sum((rule_risk_score >= 2)::int), 0), 4) AS precision, round(1.0 * sum(((rule_risk_score >= 2) AND is_fraud = 1)::int) / NULLIF(sum(is_fraud), 0), 4) AS recall FROM scored, cut WHERE scored.trans_datetime > cut.ts) TO 'outputs/rules_backtest_test.csv' WITH (FORMAT csv, HEADER true)
