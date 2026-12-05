def match(taste, movie):
    # taste: how much you like each genre [action, romance, horror, comedy]
    # movie: how much of each genre the movie has
    # return one number: how much you'll enjoy it
    return sum([(genre * genre_movie) for genre, genre_movie in zip(taste, movie)])
        