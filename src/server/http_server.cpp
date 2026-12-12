#include "server/http_server.hpp"

#include "server/ws_session.hpp"

#include <algorithm>
#include <boost/beast/core.hpp>
#include <boost/beast/http.hpp>
#include <boost/beast/websocket.hpp>
#include <nlohmann/json.hpp>
#include <poll.h>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/socket.h>
#include <sys/time.h>
#include <utility>

namespace server {

namespace beast = boost::beast;
namespace websocket = beast::websocket;
using tcp = boost::asio::ip::tcp;

namespace {

void set_socket_timeout(tcp::socket& socket, int seconds) {
    struct timeval tv {};
    tv.tv_sec = seconds;
    tv.tv_usec = 0;
    const int fd = socket.native_handle();
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}

std::string strip_query(std::string_view target) {
    const std::size_t pos = target.find('?');
    if (pos == std::string_view::npos) {
        return std::string(target);
    }
    return std::string(target.substr(0, pos));
}

} // namespace

HttpServer::HttpServer(uint16_t port, std::size_t request_threads, std::size_t ws_threads,
                       std::shared_ptr<ApiHandlers> handlers)
    : port_(port), handlers_(std::move(handlers)), acceptor_(ioc_),
      request_pool_(std::max<std::size_t>(1, request_threads)),
      ws_pool_(std::max<std::size_t>(1, ws_threads)) {
    if (!handlers_) {
        throw std::invalid_argument("HttpServer requires non-null ApiHandlers");
    }
}

HttpServer::~HttpServer() {
    stop();
}

void HttpServer::start() {
    if (running_.exchange(true, std::memory_order_acq_rel)) {
        return;
    }

    const tcp::endpoint endpoint(tcp::v4(), port_);
    acceptor_.open(endpoint.protocol());
    acceptor_.set_option(boost::asio::socket_base::reuse_address(true));
    acceptor_.bind(endpoint);
    acceptor_.listen(boost::asio::socket_base::max_listen_connections);
    port_ = acceptor_.local_endpoint().port();

    acceptor_thread_ = std::thread(&HttpServer::accept_loop, this);
}

void HttpServer::stop() {
    if (!running_.exchange(false, std::memory_order_acq_rel)) {
        return;
    }

    if (acceptor_thread_.joinable()) {
        acceptor_thread_.join();
    }

    beast::error_code ec;
    if (acceptor_.is_open()) {
        acceptor_.close(ec);
    }

    request_pool_.shutdown();
    ws_pool_.shutdown();
}

uint16_t HttpServer::port() const noexcept {
    return port_;
}

bool HttpServer::is_running() const noexcept {
    return running_.load(std::memory_order_acquire);
}

void HttpServer::accept_loop() {
    const int acceptor_fd = acceptor_.native_handle();

    while (running_.load(std::memory_order_acquire)) {
        struct pollfd pfd {};
        pfd.fd = acceptor_fd;
        pfd.events = POLLIN;

        const int ready = ::poll(&pfd, 1, 100);
        if (ready <= 0) {
            continue;
        }
        if ((pfd.revents & POLLIN) == 0) {
            continue;
        }

        auto socket = std::make_shared<tcp::socket>(ioc_);
        beast::error_code ec;
        acceptor_.accept(*socket, ec);
        if (ec) {
            continue;
        }

        try {
            (void)request_pool_.submit([this, sock = std::move(socket)]() mutable {
                handle_connection(std::move(*sock));
            });
        } catch (const std::exception&) {
            beast::error_code close_ec;
            socket->close(close_ec);
        }
    }
}

void HttpServer::handle_connection(tcp::socket socket) {
    set_socket_timeout(socket, 15);
    beast::flat_buffer buffer;

    while (running_.load(std::memory_order_acquire)) {
        http::request_parser<http::string_body> parser;
        parser.body_limit(1024 * 1024);

        beast::error_code ec;
        http::read(socket, buffer, parser, ec);
        if (ec) {
            break;
        }

        auto req = parser.release();

        if (websocket::is_upgrade(req)) {
            const std::string path = strip_query(req.target());
            if (path == "/ws/search") {
                set_socket_timeout(socket, 60);
                auto ws_sock = std::make_shared<tcp::socket>(std::move(socket));
                try {
                    (void)ws_pool_.submit([sock = std::move(ws_sock), req = std::move(req),
                                           handlers = handlers_, &running = running_]() mutable {
                        run_ws_session(std::move(*sock), req, std::move(handlers), running);
                    });
                } catch (const std::exception&) {
                    beast::error_code close_ec;
                    ws_sock->close(close_ec);
                }
                return;
            }

            http::response<http::string_body> res{http::status::not_found, req.version()};
            res.set(http::field::content_type, "application/json");
            res.keep_alive(false);
            res.body() = nlohmann::json({{"error", "Unknown WebSocket endpoint"}}).dump();
            res.prepare_payload();
            http::write(socket, res, ec);
            break;
        }

        auto res = handlers_->handle_request(req);
        http::write(socket, res, ec);
        if (ec || !res.keep_alive()) {
            break;
        }
    }

    beast::error_code ec;
    socket.shutdown(tcp::socket::shutdown_send, ec);
}

} // namespace server
