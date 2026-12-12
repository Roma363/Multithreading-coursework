#pragma once

#include "server/api_handlers.hpp"

#include <atomic>
#include <boost/asio/ip/tcp.hpp>
#include <boost/beast/http.hpp>
#include <memory>

namespace server {

void run_ws_session(boost::asio::ip::tcp::socket socket,
                    const boost::beast::http::request<boost::beast::http::string_body>& upgrade_req,
                    std::shared_ptr<ApiHandlers> handlers, const std::atomic<bool>& running);

} // namespace server
