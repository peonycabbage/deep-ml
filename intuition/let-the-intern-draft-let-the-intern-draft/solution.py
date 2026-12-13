def accept(draft, big_choice):
    # draft: the next words the small model guessed, in order, e.g. ["fox", "jumped", "on"]
    # big_choice: what the big model would write at each spot, given the draft before it; one longer than draft
    # return the words to add to the text this round
    words_added = []
    for d , b in zip(draft, big_choice):
        if d != b:
            words_added.append(b)
            return words_added
        words_added.append(d)

    words_added.append(big_choice[-1])
    return words_added