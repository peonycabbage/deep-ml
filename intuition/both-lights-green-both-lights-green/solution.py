def chance_both(log):
    # log: a list of days, each [first_green, second_green]: 1 if that light was green that day, 0 if not
    # return the chance that both lights are green on a day
    count = 0
    for f_g, s_g in log:
        if f_g !=1:
            continue
        if s_g !=1:
            continue
        else:
            count+=1

    return count/len(log)