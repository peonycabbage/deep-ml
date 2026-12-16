def step_time(work, bytes_moved, compute_speed, memory_speed):
    # work: operations this step needs
    # bytes_moved: bytes it needs to move in and out of memory
    # compute_speed: operations the chip does per second
    # memory_speed: bytes the chip moves per second, at the same time as the math
    # return how many seconds the step takes

    compute_time = work / compute_speed
    memory_time = bytes_moved / memory_speed
    return max(compute_time, memory_time)
    
