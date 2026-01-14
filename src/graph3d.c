#ifndef GRAPH3D
#define GRAPH3D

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
    Vector3 pos;
    float radius;
    Color color;
} node3d_t;

typedef struct {
    unsigned int size;
    unsigned int capacity;
    node3d_t *adj_list;
} graph3d_t;

static inline float Random(float min, float max){
    return min + (rand() / RAND_MAX) * (max - min);
}

void AppendNeighbour(node3d_t *node, node3d_t *neighbour) {
    if (node->capacity == node->size){
        node->capacity = node->capacity * 2 + 1;
        node->neighbours = realloc(node->neighbours,
                sizeof(*node->neighbours) * node->capacity);
    }

    node->neighbours[node->size] = neighbour;
    node->size ++;
}

void AppendNode(graph3d_t *graph, const node3d_t *node){
    if (graph->capacity == graph->size){
        graph->capacity = graph->capacity * 2 + 1;
        graph->adj_list = realloc(graph->adj_list,
                sizeof(*graph->adj_list) * graph->capacity);
    }

    graph->adj_list[graph->size] = *node;
    graph->size ++;
}

graph3d_t CreateDenseGraph(unsigned int n){
    node3d_t *adj_list = calloc(n, sizeof(node3d_t));
    for (unsigned int i = 0; i < n; i++){
        node3d_t **neighbours = calloc(n, sizeof(*neighbours));
        adj_list[i].size = n;
        adj_list[i].neighbours = neighbours;

        for (unsigned int j = 0; j < n; j++)
            neighbours[j] = &adj_list[j];
    }
    return (graph3d_t) {.size = n, .capacity = n, .adj_list = adj_list};
}

graph3d_t CreateRandomGraph(unsigned int n){
    node3d_t *adj_list = calloc(n, sizeof(node3d_t));
    
    for (unsigned int i = 0; i < n; i++){
        const unsigned int random = rand() % (n+1) ; //possible self-loop
        node3d_t *node = &adj_list[i];
        for (unsigned int j = 0; j < random; j++){
            node3d_t *neighbour_node = &adj_list[rand() % n];//5 is coprime
            AppendNeighbour(node, neighbour_node);
            AppendNeighbour(neighbour_node, node);
        }
    }
    return (graph3d_t) {.size = n, .capacity = n, .adj_list = adj_list};
}

void DestroyGraph(graph3d_t graph){
    for (unsigned int i = 0; i < graph.size; i++){
        free(graph.adj_list[i].neighbours);
    }
    free(graph.adj_list);
}

void DrawNodes(graph3d_t graph){
    for (unsigned int i = 0; i < graph.size; i++){
        node3d_t *node = &graph.adj_list[i];
        DrawSphere(node->pos, node->radius, node->color);
    }
}

void DrawEdges(graph3d_t graph){
    for (unsigned int i = 0; i < graph.size; i++){
        node3d_t *node = &graph.adj_list[i];
        for (unsigned int j = 0; j < node->size; j++){
            const node3d_t *neighbour = node->neighbours[j];
            Vector3 start = {node->pos.x, node-> pos.y, node->pos.z};
            Vector3 end = {neighbour->pos.x, neighbour-> pos.y, neighbour-> pos.z};
            const float thickness = 2;
            const int poly = 2;
            DrawCylinderEx(start, end, thickness, thickness, poly, BLACK);
        }
    }
}

static void SpringUpdate(graph3d_t graph, float k, float eq_dist){
    for (unsigned int i = 0; i < graph.size; i++){
        node3d_t *node = &graph.adj_list[i];
        Vector3 force = {0};

        for(unsigned int j = 0; j < node->size; j++){
            const node3d_t *neighbour = (node->neighbours)[j];
            if (neighbour == node) continue;

            const float dist = sqrt((node->pos.x - neighbour->pos.x)*
                    (node->pos.x - neighbour->pos.x) + 
                    (node->pos.y - neighbour->pos.y) *
                    (node->pos.y - neighbour->pos.y) +
                    (node->pos.z - neighbour->pos.z) *
                    (node->pos.z - neighbour->pos.z)
                    );

            const Vector3 diff = {
                node->pos.x - neighbour->pos.x,
                node->pos.y - neighbour->pos.y,
                node->pos.z - neighbour->pos.z
                };

            if (fabs(dist) > EPSILON){
                force.x += diff.x / dist * (eq_dist - dist) * k;
                force.y += diff.y / dist * (eq_dist - dist) * k;
                force.z += diff.z / dist * (eq_dist - dist) * k;
            }else {
                float theta = Random(0.1f, 2.1f) * PI;
                float phi = Random(0.1f, 2.1f) * PI;
                force.x += sin(theta)*cos(phi) * k;
                force.y += sin(phi) * k;
                force.z += cos(theta)*cos(phi) * k;
            }

        }

        float delta_time = GetFrameTime();
        const Vector3 origin = {0};
        const Vector3 diff = {origin.x - node->pos.x, origin.y - node->pos.y, origin.z - node->pos.z};
        force.x += diff.x * k;
        force.y += diff.y * k;
        force.z += diff.z * k;

        node->pos.x += force.x * delta_time;
        node->pos.y += force.y * delta_time;
        node->pos.z += force.z * delta_time;
    }
}

void DrawGraph(graph3d_t graph, float k, float eq_dist){
    for (unsigned int i = 0; i < graph.size; i++){
        node3d_t *node = &graph.adj_list[i];
        node->radius = Random(20.0f, 30.0f);
        node->color  = (Color){255 / graph.size*i, 128, 128, .a = 255};
    }

    SpringUpdate(graph, k, eq_dist);
    DrawEdges(graph);
    DrawNodes(graph);
}

void MouseDragNode(graph3d_t graph, Camera2D camera) {
   Vector2 mp = GetScreenToWorld2D(GetMousePosition(), camera);
   static node3d_t *target = NULL;
   for (unsigned int i = 0; i < graph.size; i++){
       node3d_t *node = &graph.adj_list[i];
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

void MouseDragScene(Camera2D *camera) {
   if (IsMouseButtonDown(MOUSE_BUTTON_RIGHT)){
       Vector2 dmp = GetMouseDelta();
       camera->target.x -= dmp.x;
       camera->target.y -= dmp.y;
   }
}

//static float x = 0;
//void MouseZoomScene(Camera3D *camera) {
//    x += GetMouseWheelMove();
//    printf("x:%f\n", x);
//    camera->zoom = exp(x);
//}

#endif //GRAPH3D
