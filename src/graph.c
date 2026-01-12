#ifndef GRAPHS 
#define GRAPHS

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <assert.h>
#include "raylib.h"
#define EPSILON 0.01f

typedef struct node{
    unsigned size;
    unsigned capacity;
    struct node **neighbours; //point back to the graph to avoid duplicates
    //drawing info
    Vector2 pos;
    float radius;
    Color color;
} node_t;

typedef struct {
    unsigned int size;
    unsigned int capacity;
    node_t *adj_list;
} graph_t;

static inline float Random(float min, float max){
    return min + (rand() / RAND_MAX) * (max - min);
}

void AppendNeighbour(node_t *node, node_t *neighbour) {
    if (node->capacity == node->size){
        node->capacity = node->capacity * 2 + 1;
        node->neighbours = realloc(node->neighbours,
                sizeof(*node->neighbours) * node->capacity);
    }

    node->neighbours[node->size] = neighbour;
    node->size ++;
}

void AppendNode(graph_t *graph, const node_t *node){
    if (graph->capacity == graph->size){
        graph->capacity = graph->capacity * 2 + 1;
        graph->adj_list = realloc(graph->adj_list,
                sizeof(*graph->adj_list) * graph->capacity);
    }

    graph->adj_list[graph->size] = *node;
    graph->size ++;
}

graph_t CreateDenseGraph(unsigned int n){
    node_t *adj_list = calloc(n, sizeof(node_t));
    for (unsigned int i = 0; i < n; i++){
        node_t **neighbours = calloc(n, sizeof(*neighbours));
        adj_list[i].size = n;
        adj_list[i].neighbours = neighbours;

        for (unsigned int j = 0; j < n; j++)
            neighbours[j] = &adj_list[j];
    }
    return (graph_t) {.size = n, .capacity = n, .adj_list = adj_list};
}

graph_t CreateRandomGraph(unsigned int n){
    node_t *adj_list = calloc(n, sizeof(node_t));
    
    for (unsigned int i = 0; i < n; i++){
        const unsigned int random = rand() % (n+1) ; //possible self-loop
        node_t *node = &adj_list[i];
        for (unsigned int j = 0; j < random; j++){
            node_t *neighbour_node = &adj_list[rand() % n];//5 is coprime
            AppendNeighbour(node, neighbour_node);
            AppendNeighbour(neighbour_node, node);
        }
    }
    return (graph_t) {.size = n, .capacity = n, .adj_list = adj_list};
}

void DestroyGraph(graph_t graph){
    for (unsigned int i = 0; i < graph.size; i++){
        free(graph.adj_list[i].neighbours);
    }
    free(graph.adj_list);
}

void DrawNodes(graph_t graph){
    for (unsigned int i = 0; i < graph.size; i++){
        node_t *node = &graph.adj_list[i];
        DrawCircle((int)node-> pos.x, (int)node->pos.y, node->radius, node->color);
    }
}

void DrawEdges(graph_t graph){
    for (unsigned int i = 0; i < graph.size; i++){
        node_t *node = &graph.adj_list[i];
        for (unsigned int j = 0; j < node->size; j++){
            const node_t *neighbour = node->neighbours[j];
            Vector2 start = {node->pos.x, node-> pos.y};
            Vector2 end = {neighbour->pos.x, neighbour-> pos.y};
            const float thickness = 3;
            DrawLineEx(start, end, thickness, BLACK);
        }
    }
}

static void SpringUpdate(graph_t graph, Vector2 origin, float k, float eq_dist){

    for (unsigned int i = 0; i < graph.size; i++){
        node_t *node = &graph.adj_list[i];
        Vector2 force = {0};

        for(unsigned int j = 0; j < node->size; j++){
            const node_t *neighbour = (node->neighbours)[j];
            if (neighbour == node) continue;

            const float dist = sqrt((node->pos.x - neighbour->pos.x)*
                    (node->pos.x - neighbour->pos.x) + 
                    (node->pos.y - neighbour->pos.y) *
                    (node->pos.y - neighbour->pos.y)
                    );

            const Vector2 diff = {node->pos.x - neighbour->pos.x, node->pos.y - neighbour->pos.y};

            if (fabs(dist) > EPSILON){
                force.x += diff.x / dist * (eq_dist - dist) * k;
                force.y += diff.y / dist * (eq_dist - dist) * k;
            }else {
                float angle = Random(0.0f, 2.0f) * PI;
                force.x += cos(angle) * k;
                force.y += sin(angle) * k;
            }

        }
        float delta_time = GetFrameTime();
        const Vector2 diff = {origin.x - node->pos.x, origin.y - node->pos.y};
        force.x += diff.x * k;
        force.y += diff.y * k;
        node->pos.x += force.x * delta_time;
        node->pos.y += force.y * delta_time;
    }
}

void DrawGraph(graph_t graph, Vector2 origin){
    for (unsigned int i = 0; i < graph.size; i++){
        node_t *node = &graph.adj_list[i];
        node->radius = Random(20.0f, 30.0f);
        node->color  = (Color){255 / graph.size*i, 128, 128, .a = 255};
    }

    float k = 0.3;
    float eq_dist = 150;
    SpringUpdate(graph, origin, k, eq_dist);
    DrawEdges(graph);
    DrawNodes(graph);
}

void MouseDrag(graph_t graph) {
   Vector2 mp = GetMousePosition();
   static node_t *target = NULL;
   for (unsigned int i = 0; i < graph.size; i++){
       node_t *node = &graph.adj_list[i];
       const float x = node->pos.x;
       const float y = node->pos.y;
       const float radius = node->radius;
       bool is_in = (x - radius < mp.x) &&
                    (mp.x < x + radius) &&
                    (y - radius < mp.y) &&
                    (mp.y < y + radius);
       bool mouse_pressed = IsMouseButtonPressed(MOUSE_BUTTON_LEFT) ;
       if ((is_in && mouse_pressed) || target == node ){
           node->pos.x = mp.x;
           node->pos.y = mp.y;
           target = node;
       }
   }

   if (IsMouseButtonUp(MOUSE_BUTTON_LEFT)){
       target = NULL;
   }
}


void DrawGraph3D (graph_t graph){
    Camera3D camera = {
        .position = (Vector3){ 10.0f, 10.0f, 10.0f },
        .target = (Vector3){ 0.0f, 0.0f, 0.0f },
        .up = (Vector3){ 0.0f, 1.0f, 0.0f },
        .fovy = 45.0f,
        .projection = CAMERA_PERSPECTIVE,
    };

    (void) camera;
    (void) graph;
}

#endif //GRAPHS
