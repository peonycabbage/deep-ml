import math

def tag(vector, position):
    # vector: a query or a key, [x, y]
    # position: where its word sits in the sentence, 0, 1, 2, ...
    # return the vector with the position worked in
    x, y = vector
    cos_angle = math.cos(position)
    sin_angle = math.sin(position)

    return[
        x * cos_angle - y * sin_angle,
        x * sin_angle + y * cos_angle,
    ]