import math 

def route(scores, capacity):
    # scores: one row per word, one score per expert (a numpy array, 8 x 8); higher suits better
    # capacity: the most words one expert can take
    # return one row per word: a weight for each expert, 0 for those it doesn't visit, adding up to 1
    num_experts = len(scores[0])
    used = [0] * num_experts
    results = []

    for word_scores in scores:
        ranked_experts = sorted(range(num_experts),
        key=lambda expert: word_scores[expert],
        reverse=True)

        chosen = []
        for expert in ranked_experts:
            if used[expert] < capacity:
                chosen.append(expert)
                used[expert] +=1
                if len(chosen) == 2:
                    break
        
        weights = [0.0] * num_experts
        if chosen:
            selected_scores = [word_scores[expert] for expert in chosen]
            largest = max(selected_scores)
            exp_scores = [math.exp(score - largest) for score in selected_scores]
            total = sum(exp_scores)

            for expert, exp_scores in zip(chosen, exp_scores):
                weights[expert] = exp_scores / total
            results.append(weights)
    return results