def update(average, count, new_value):
    # average: the average so far, over `count` values (both 0 at the start)
    # count: how many values that average was over (0 at the start)
    # new_value: the value that just arrived
    # return the new average, without keeping the old values
    old_sum = average * count
    new_sum = old_sum + new_value
    return new_sum / (count+1)
