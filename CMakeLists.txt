cmake_minimum_required(VERSION 3.20)
project(MultithreadingSearchEngine VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(ENABLE_TSAN "Enable ThreadSanitizer (-fsanitize=thread)" OFF)
option(BUILD_TESTING "Build unit tests" ON)

find_package(Threads REQUIRED)
find_package(Boost REQUIRED COMPONENTS system)
find_package(nlohmann_json REQUIRED)
find_package(CURL REQUIRED)

# Common compiler flags
add_library(project_options INTERFACE)
target_compile_options(project_options INTERFACE
    -Wall
    -Wextra
    -Wpedantic
)

if(ENABLE_TSAN)
    message(STATUS "ThreadSanitizer (TSan) enabled")
    target_compile_options(project_options INTERFACE
        -fsanitize=thread
        -fno-omit-frame-pointer
        -g
    )
    target_link_options(project_options INTERFACE
        -fsanitize=thread
    )
endif()

# Core library
add_library(search_core STATIC
    src/core/config.cpp
    src/core/thread_pool.cpp
    src/index/document_store.cpp
    src/index/inverted_index.cpp
    src/index/tokenizer.cpp
    src/llm/ollama_client.cpp
    src/llm/ollama_queue.cpp
    src/server/api_handlers.cpp
    src/server/http_server.cpp
    src/server/ws_session.cpp
)

target_include_directories(search_core
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(search_core
    PUBLIC
        project_options
        Threads::Threads
        Boost::system
        nlohmann_json::nlohmann_json
        CURL::libcurl
)

# Server executable
add_executable(search_server
    src/main.cpp
)

target_link_libraries(search_server
    PRIVATE
        search_core
)

# CLI client executable (added in Phase 6)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/cli/main.cpp")
    add_executable(search
        src/cli/main.cpp
    )
    target_link_libraries(search
        PRIVATE
            search_core
    )
    if(NOT ENABLE_TSAN)
        add_custom_command(TARGET search POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_FILE:search>
                ${CMAKE_CURRENT_SOURCE_DIR}/search
            COMMENT "Copying search CLI binary to repository root"
        )
    endif()
endif()

# Tests
if(BUILD_TESTING)
    enable_testing()
    find_package(GTest REQUIRED)
    include(GoogleTest)

    add_executable(test_smoke
        tests/test_smoke.cpp
    )
    target_link_libraries(test_smoke
        PRIVATE
            search_core
            GTest::gtest_main
    )
    gtest_discover_tests(test_smoke DISCOVERY_MODE PRE_TEST)

    add_executable(test_thread_pool
        tests/test_thread_pool.cpp
    )
    target_link_libraries(test_thread_pool
        PRIVATE
            search_core
            GTest::gtest_main
    )
    gtest_discover_tests(test_thread_pool DISCOVERY_MODE PRE_TEST)

    add_executable(test_concurrent_hash_map
        tests/test_concurrent_hash_map.cpp
    )
    target_link_libraries(test_concurrent_hash_map
        PRIVATE
            search_core
            GTest::gtest_main
    )
    gtest_discover_tests(test_concurrent_hash_map DISCOVERY_MODE PRE_TEST)

    add_executable(test_inverted_index
        tests/test_inverted_index.cpp
    )
    target_compile_definitions(test_inverted_index
        PRIVATE
            SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
    )
    target_link_libraries(test_inverted_index
        PRIVATE
            search_core
            GTest::gtest_main
    )
    gtest_discover_tests(test_inverted_index DISCOVERY_MODE PRE_TEST)

    add_executable(test_ollama_queue
        tests/test_ollama_queue.cpp
    )
    target_link_libraries(test_ollama_queue
        PRIVATE
            search_core
            GTest::gtest_main
    )
    gtest_discover_tests(test_ollama_queue DISCOVERY_MODE PRE_TEST)
endif()
