# '''
# Author: geke 18684706805@163.com
# Date: 2024-05-14 16:15:35
# LastEditors: geke 18684706805@163.com
# LastEditTime: 2024-05-14 16:48:38
# FilePath: \undefinedd:\OneDrive\收纳\particulars\中石大\代码\optimization\pretrain\dag_generate.py
# Description: DAG生成加拉直
# '''
# 这是默认设置,请设置`customMade`, 打开koroFileHeader查看配置 进行设置: https://github.com/OBKoro1/koro1FileHeader/wiki/%E9%85%8D%E7%BD%AE

import random
from collections import deque
import matplotlib.pyplot as plt
import networkx as nx

# dag生成
def generate_dag(num_vertices, probability=0.3):
    """
    Generate a random Directed Acyclic Graph (DAG) with a given number of vertices.
    Ensures each vertex has at least one incoming or outgoing edge.
    
    Parameters:
    - num_vertices: int, the number of vertices in the graph.
    - probability: float, the probability of an edge between any two vertices.
    
    Returns:
    - graph: dict, a dictionary representing the DAG where keys are vertex identifiers
             and values are lists of adjacent vertices.
    """
    vertices = [chr(65 + i) for i in range(num_vertices)]  # Create vertex labels A, B, C, ...
    graph = {v: [] for v in vertices}  # Initialize the graph with empty adjacency lists
    
    # Create initial edges based on probability
    for i in range(num_vertices):
        for j in range(i + 1, num_vertices):
            if random.random() < probability:
                graph[vertices[i]].append(vertices[j])
                
    ##### Ensure each vertex has at least one incoming or outgoing edge
    for i in range(num_vertices):
        if not graph[vertices[i]] and (i == 0 or all(not graph[v] for v in vertices[:i])):
            # If no outgoing edge and no previous vertices have outgoing edges, add an edge to the next vertex if possible
            if i + 1 < num_vertices:
                graph[vertices[i]].append(vertices[i + 1])
        if i > 0 and all(vertices[i] not in graph[v] for v in vertices[:i]):
            # If no incoming edges, add an edge from a previous vertex
            graph[vertices[random.randint(0, i-1)]].append(vertices[i])
    
    return graph

# dag拉直
def kahn_topological_sort(graph):
    # Calculate in-degrees of all nodes
    in_degree = {u: 0 for u in graph}
    for u in graph:
        for v in graph[u]:
            in_degree[v] += 1

    # Queue to hold all vertices with in-degree of 0
    queue = deque([u for u in graph if in_degree[u] == 0])
    top_order = []

    # Number of visited vertices
    visited_count = 0

    # Process until the queue is empty
    while queue:
        # Extract front of queue and add it to topological order
        u = queue.popleft()
        top_order.append(u)

        # For each adjacent vertex v of u, reduce in-degree by 1
        for v in graph[u]:
            in_degree[v] -= 1
            # If in-degree becomes zero, add it to queue
            if in_degree[v] == 0:
                queue.append(v)

        visited_count += 1

    # Check if there was a cycle
    if visited_count != len(graph):
        return None  # There is a cycle, so topological sorting is not possible
    return top_order

# dag绘制
def plot_dag(graph):
    # Create a directed graph
    G = nx.DiGraph()
    
    # Add nodes and edges to the graph
    for node, edges in graph.items():
        G.add_node(node)
        for edge in edges:
            G.add_edge(node, edge)

    # Create layout for nodes
    pos = nx.spring_layout(G)
    
    # Draw the nodes and edges
    nx.draw(G, pos, with_labels=True, node_size=2000, node_color='skyblue', font_size=16, font_weight='bold', edge_color='gray')
    plt.title("Visual Representation of the Generated DAG")
    plt.show()

# Generate a random DAG with 6 vertices and edge probability of 30%
generated_graph = generate_dag(6, 0.3)
topological_order = kahn_topological_sort(generated_graph)


# Print the generated DAG
plot_dag(generated_graph)
print("Generated DAG:")
for vertex, edges in generated_graph.items():
    print(f"{vertex}: {edges}")
print("Topological ordering of the given graph is:", topological_order)