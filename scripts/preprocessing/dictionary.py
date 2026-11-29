"""Field-level contract for the forecasting matrices and retrospective candidates."""
import pandas as pd


def write_dictionary(out):
    fields=[]
    def add(field,role,unit,definition,network="both",support="well"):
        fields.append(dict(field=field,network=network,role=role,unit=unit,spatial_support=support,
                           definition=definition))
    add("station_key","join_only","identifier","Source-network station/district/coordinate key. Use only for grouping.")
    add("forecast_origin","join_only","source-clock timestamp","Scheduled first day of month or nominal six-hour timestamp.")
    add("horizon","task_selector","calendar months or hours","Select a single lead before fitting or evaluation.")
    add("target_observed_at","target_metadata","source-clock timestamp","Actual date/time of the future measurement. Exclude from X.")
    add("target_value","target","manual mbgl or telemetry signed m","Observed future value. Sign/reference of telemetry unconfirmed.")
    for axis,fn in [("sin","sine"),("cos","cosine")]:
        add(f"month_{axis}","origin_known","dimensionless",f"{fn} of 2π × (origin month − 1) / 12.",support="calendar")
        add(f"hour_{axis}","origin_known","dimensionless",f"{fn} of 2π × source-clock origin hour / 24.","telemetry","calendar")
    add("southwest_monsoon","origin_known","boolean","Origin is in June–September, a calendar-season proxy. Actual onset varies.",support="calendar")
    unit="manual mbgl or telemetry signed m"
    for i in (1,2,3):
        add(f"gw_lag{i}","conditional_history",unit,f"Observed level exactly {i} prior calendar month(s) or six-hour slot(s). Missing slots remain null.")
    add("gw_mean3","conditional_history",unit,"Arithmetic mean of all three exact prior slots. All required.")
    add("gw_change2","conditional_history",unit,"Lag 1 minus lag 3, spanning two nominal slots.")
    add("gw_trend_per_slot","conditional_history","m per month or m per 6 h","Endpoint change divided by two nominal slots. Requires both endpoints.")
    for scope in ("point","mandal"):
        net="both" if scope=="point" else "manual"
        spatial="Hyderabad export point (shared city covariate)" if scope=="point" else "prior well's reported district and mandal"
        for days in (7,30):
            add(f"{scope}_rain_{days}d_mm","conditional_history","mm",f"Sum of {days} consecutive daily rain values through origin date minus 2 days.",net,spatial)
        for metric in ("tmin","tmax"):
            add(f"{scope}_{metric}_7d_c","conditional_history","°C",f"Mean of seven consecutive daily {metric} values through origin date minus 2 days.",net,spatial)
    add("point_rain_api7_mm","conditional_history","mm","Seven-day antecedent precipitation index, weights 1, 0.85, …, 0.85⁶ from newest to oldest, ending D−2.",support="Hyderabad export point")
    add("point_et0_7d_mm","conditional_history","mm","Sum of seven consecutive daily FAO reference ET0 values ending D−2.",support="Hyderabad export point")
    add("prior_well_aquifer","conditional_history","source category","Same well's recorded aquifer class from the prior calendar month. No map-based imputation.","manual")
    add("gw_lag1_observed_at","lineage_only","source-clock timestamp","Observed timestamp supporting the first lag, if present.")
    add("weather_window_end","lineage_only","calendar date","Requested end date of complete daily windows. This is not a publication timestamp.")
    pd.DataFrame(fields).to_csv(out/"feature_dictionary.csv",index=False)

