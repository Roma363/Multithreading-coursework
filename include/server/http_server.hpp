#pragma once

#include "core/thread_pool.hpp"
#include "server/api_handlers.hpp"

#include <atomic>
#include <boost/asio/io_context.hpp>
#include <boost/asio/ip/tcp.hpp>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <thread>

namespace server {

class HttpServer {
public:
    HttpServer(uint16_t port, std::size_t request_threads, std::size_t ws_threads,
               std::shared_ptr<ApiHandlers> handlers);
    ~HttpServer();

    HttpServer(const HttpServer&) = delete;
    HttpServer& operator=(const HttpServer&) = delete;
    HttpServer(HttpServer&&) = delete;
    HttpServer& operator=(HttpServer&&) = delete;

    void start();
    void stop();

    [[nodiscard]] uint16_t port() const noexcept;
    [[nodiscard]] bool is_running() const noexcept;

private:
    void accept_loop();
    void handle_connection(boost::asio::ip::tcp::socket socket);

    uint16_t port_;
    std::shared_ptr<ApiHandlers> handlers_;

    boost::asio::io_context ioc_;
    boost::asio::ip::tcp::acceptor acceptor_;

    core::ThreadPool request_pool_;
    core::ThreadPool ws_pool_;

    std::atomic<bool> running_{false};
    std::thread acceptor_thread_;
};

} // namespace server
