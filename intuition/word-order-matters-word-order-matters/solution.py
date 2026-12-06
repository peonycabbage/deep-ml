import math

def position_tag(position, length):
    # position: where the word is (0 = the first word)
    # length: how many words the sentence has
    # return a list of numbers (at most 16) to add to that word
    tag = []
    for i in range(8):
        angle = position / (10_000 ** (i/8))
        tag.append(math.sin(angle))
        tag.append(math.cos(angle))
    return tag
