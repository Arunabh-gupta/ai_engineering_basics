import numbers
import math

def get_dimension(vector: list[float]):
    return len(vector)

def cosine_similarity(vector_a: list[float], vector_b: list[float]) -> float:
    dimension_a = get_dimension(vector_a);    
    dimension_b = get_dimension(vector_b);
    if dimension_a != dimension_b:
        raise ValueError("Both vectors need to have same dimensions")

    if dimension_a == 0 or dimension_b == 0:
        raise ValueError("Zero dimension vector is not allowed")

    if all(isinstance(x, numbers.Number) for x in vector_a) == False or all(isinstance(x, numbers.Number) for x in vector_b) == False:
        raise ValueError("Non numeric values are not allowed in a vector")

    dot_product = 0
    for i in range(0, len(vector_a)):
        dot_product += vector_a[i] * vector_b[i]

    magnitude_a = math.sqrt(sum(x**2 for x in vector_a))
    magnitude_b = math.sqrt(sum(x**2 for x in vector_b))

    if magnitude_a == 0 or magnitude_b == 0:
        raise ValueError("Zero magnitude vector is not allowed")

    return dot_product / (magnitude_a * magnitude_b)


# test_cases = [
#     ("Identical", [1, 2, 3], [1, 2, 3], 1.0),
#     ("Scaled", [1, 2, 3], [2, 4, 6], 1.0),
#     ("Orthogonal", [1, 0, 0], [0, 1, 0], 0.0),
#     ("Opposite", [1, 2, 3], [-1, -2, -3], -1.0),
#     ("Partial Overlap", [1, 1, 0], [1, 0, 1], 0.5),
#     ("Arbitrary (45 deg)", [1, 1], [1, 0], 1.0 / math.sqrt(2)),
# ]

# for name, vec_a, vec_b, expected in test_cases:
#   result = cosine_similarity(vec_a, vec_b)
#   print(f"Result: {result}, Expected: {expected}")

# print("\nAll test vectors passed successfully!")
