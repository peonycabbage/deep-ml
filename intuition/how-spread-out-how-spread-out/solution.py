def spread(values):
    # values: a list of numbers
    # return how spread out they are (0 if all the same)
    avg = sum(values)/len(values)


    var = 0 
    for v in values:
        var += (v - avg) ** 2
    return (var / len(values)) ** 0.5