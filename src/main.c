#include <stdio.h>
#include <stdlib.h>
#include <assert.h>
#include "raylib.h"
#include "graph.c"

int main (void) {
    graph_t graph = CreateRandomGraph(10);

    const int screen_width = 600;
    const int screen_height = 600;
    const Vector2 origin = {0,0};

    SetConfigFlags(FLAG_WINDOW_RESIZABLE);
    InitWindow(screen_width, screen_height, "Graph");
    SetTargetFPS(120);

    Camera2D camera = {
        .offset = {screen_width/2,screen_height/2},
        .target = {0,0},
        .rotation = 0,
        .zoom = 1
    };

    while (!WindowShouldClose()) {
        BeginDrawing(); //BEGIN
            BeginMode2D(camera);
                ClearBackground(RAYWHITE);
                MouseDrag(graph);
                DrawGraph(graph, origin);
                float speed = 0.3;
                camera.zoom += GetMouseWheelMove()*speed;

                if (IsKeyDown(KEY_A)){
                    camera.offset.x -= speed;
                }
                if (IsKeyDown(KEY_D)){
                    camera.offset.x += speed;
                }
                if (IsKeyDown(KEY_S)){
                    camera.offset.y += speed;
                }
                if (IsKeyDown(KEY_W)){
                    camera.offset.y -= speed;
                }

            EndMode2D();
            char text[1024];
            sprintf (text, "offset: {%f, %f}", camera.offset.x, camera.offset.y);
            DrawText(text, 10, 10, 20, BLACK);
        EndDrawing(); //END
    }

    DestroyGraph(graph);
    CloseWindow();
    return 0;
}
