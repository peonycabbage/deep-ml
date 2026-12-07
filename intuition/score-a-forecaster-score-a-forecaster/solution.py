import math

def penalty(chance):
    # chance: what the forecaster gave to what actually happened (0 to 1)
    # return how much they lose (0 = perfect)
    
    if chance == 0:
        return math.inf
    return -math.log(chance)
