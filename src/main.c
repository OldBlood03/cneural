#include <stdio.h>
#include <stdlib.h>
#include <assert.h>
#include "raylib.h"
#include "neuralnet.c"
//#include "graph.c"

//static void DrawSomeGraph(){
//    graph_t graph = CreateRandomGraph(10);
//
//    const int screen_width = 600;
//    const int screen_height = 600;
//
//    SetConfigFlags(FLAG_WINDOW_RESIZABLE);
//    InitWindow(screen_width, screen_height, "Graph");
//    SetTargetFPS(120);
//
//
//    // Camera2D, defines position/orientation in 2d space
//    Camera2D camera = {
//        .offset = {screen_width / 2, screen_height / 2},
//        .target = {0,0},
//        .rotation = 0,
//        .zoom = 1,
//    };
//
//    InitNodes(&graph);
//
//
//    const float k = 0.3;
//    const float eq_dist = 300;
//    while (!WindowShouldClose()) {
//        //UpdateCamera(&camera, CAMERA_ORBITAL);
//        BeginDrawing(); //BEGIN
//            BeginMode2D(camera);
//                ClearBackground(RAYWHITE);
//                MouseDragNode(graph, camera);
//                MouseDragScene(&camera);
//                MouseZoomScene(&camera);
//
//                DrawNodes(graph);
//                DrawEdges(graph);
//                SpringUpdate(graph, k, eq_dist);
//
//            EndMode2D();
//        EndDrawing(); //END
//    }
//
//    DestroyGraph(graph);
//    CloseWindow();
//}

int main (void) {
    float data[] = {0.5, -0.5};
    float y[] = {1.0, 1.0};
    unsigned int network_structure[] = {2,3,2};

    network_t network = CreateNetwork(network_structure, sizeof(network_structure) / sizeof(unsigned int));
    gradient_network_t gradient = CreateGradientNetwork(network);

    OneInitializeWeights(&network);
    ForwardPass(&network, data);
    BackPass(&gradient, network, y);
    //GradientDescent(&network, gradient);
    PrintActivations(network);
    PrintGradient(gradient);

    DestroyNetwork(network);
    DestroyGradient(gradient);
    return 0;
}
