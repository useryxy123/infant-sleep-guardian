set(MAIN_SRCS
    "main.cpp"
    "posture_model.c"
    "sleep_posture_xnor.c"
)

set(FACE_VISIBILITY_MODEL_ENABLED 0)
set(FACE_VISIBILITY_MODEL_PLACEHOLDER 0)
set(FACE_VISIBILITY_MODEL_C "${CMAKE_CURRENT_LIST_DIR}/face_visibility_model.c")
set(FACE_VISIBILITY_MODEL_H "${CMAKE_CURRENT_LIST_DIR}/face_visibility_model.h")
set(FACE_VISIBILITY_MODEL_RAW "${CMAKE_CURRENT_LIST_DIR}/face_visibility_model_raw.h")
if(EXISTS "${FACE_VISIBILITY_MODEL_C}" AND EXISTS "${FACE_VISIBILITY_MODEL_H}")
    if(EXISTS "${FACE_VISIBILITY_MODEL_RAW}")
        file(READ "${FACE_VISIBILITY_MODEL_RAW}" FACE_VISIBILITY_MODEL_RAW_CONTENT)
        string(FIND "${FACE_VISIBILITY_MODEL_RAW_CONTENT}" "Placeholder model" FACE_VISIBILITY_PLACEHOLDER_POS)
        if(NOT FACE_VISIBILITY_PLACEHOLDER_POS EQUAL -1)
            set(FACE_VISIBILITY_MODEL_PLACEHOLDER 1)
        endif()
    endif()

    if(NOT FACE_VISIBILITY_MODEL_PLACEHOLDER)
        list(APPEND MAIN_SRCS "face_visibility_model.c")
        set(FACE_VISIBILITY_MODEL_ENABLED 1)
    endif()
endif()

if(FACE_VISIBILITY_MODEL_ENABLED)
    message(STATUS "Face visibility model enabled")
elseif(FACE_VISIBILITY_MODEL_PLACEHOLDER)
    message(STATUS "Face visibility model placeholder detected; using face_not_visible placeholder payload")
else()
    message(STATUS "Face visibility model missing; using face_not_visible placeholder payload")
endif()

idf_component_register(
    SRCS
        ${MAIN_SRCS}
    INCLUDE_DIRS 
        "."
    REQUIRES 
        mlx90640 
        esp_driver_uart
        esp_wifi
        esp_netif
        esp_event
        esp_system
        esp_timer
        heap
        lwip
        mqtt
        driver 
)

    # Keep existing runtime behavior; only avoid build break from stricter C++ warnings in IDF 6.0.
    target_compile_options(${COMPONENT_LIB} PRIVATE -Wno-error=missing-field-initializers)
    target_compile_definitions(${COMPONENT_LIB} PRIVATE FACE_VISIBILITY_MODEL_ENABLED=${FACE_VISIBILITY_MODEL_ENABLED})
