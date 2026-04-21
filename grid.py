def get_price(hour):

    # dynamic time-of-use pricing

    if 0 <= hour < 6:
        return 5      # night (cheap)

    elif 6 <= hour < 17:
        return 8      # daytime

    elif 17 <= hour < 21:
        return 20     # peak demand

    else:
        return 10     # late evening