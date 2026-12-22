def calculate_fte_impact(
    bikes_count: int,
    manual_mins_per_bike_per_week: float,
    ai_automation_factor: float = 0.65,
    monthly_fte_hours: float = 160.0,
    hourly_cost_pkr: float = 600.0,
) -> dict:
    """
    Manual fleet coordination/inspection time ke muqable AI se bachne wale
    weekly hours, monthly FTE saved, aur estimated PKR savings calculate karta hai.
    """
    weekly_manual_hours = (bikes_count * manual_mins_per_bike_per_week) / 60.0
    weekly_hours_saved = weekly_manual_hours * ai_automation_factor
    monthly_hours_saved = weekly_hours_saved * 4.0

    fte_saved = monthly_hours_saved / monthly_fte_hours
    monthly_cost_saved_pkr = monthly_hours_saved * hourly_cost_pkr

    return {
        "weekly_manual_hours": round(weekly_manual_hours, 2),
        "weekly_hours_saved": round(weekly_hours_saved, 2),
        "monthly_hours_saved": round(monthly_hours_saved, 2),
        "fte_saved": round(fte_saved, 3),
        "monthly_cost_saved_pkr": round(monthly_cost_saved_pkr, 0),
    }


if __name__ == "__main__":
    print(calculate_fte_impact(bikes_count=30, manual_mins_per_bike_per_week=25))