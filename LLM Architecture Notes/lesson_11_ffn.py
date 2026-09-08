hidden = [0.5, -1.2, 0.8]
weights = [[0.1, 0.2, 0.3],[0.11, 0.9, 0.56],[0.45, 0.67, 0.23]]
def linear(vector, weights):
    col1 = vector[0]*weights[0][0]+vector[1]*weights[1][0]+vector[2]*weights[2][0]
    col2 = vector[0]*weights[0][1]+vector[1]*weights[1][1]+vector[2]*weights[2][1]
    col3 = vector[0]*weights[0][2]+vector[1]*weights[1][2]+vector[2]*weights[2][2]
    return [col1, col2, col3]

def relu(vector):
    return list((max(vector[0],0), max(vector[1],0), max(vector[2],0)))


print(hidden)
hidden = linear(hidden, weights)
print(hidden)
hidden = relu(hidden)
print(hidden)
hidden = linear(hidden, weights)
print(hidden)
