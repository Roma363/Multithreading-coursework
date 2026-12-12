#include "core/config.hpp"

#include <boost/asio/io_context.hpp>
#include <boost/beast/version.hpp>
#include <cstdlib>
#include <curl/curl.h>
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include <string>

namespace {

TEST(SmokeTest, DependenciesLinkAndWork) {
    nlohmann::json payload = {{"status", "ok"}, {"version", BOOST_BEAST_VERSION}};
    EXPECT_EQ(payload["status"], "ok");
    EXPECT_GT(payload["version"].get<int>(), 0);

    boost::asio::io_context ioc;
    EXPECT_FALSE(ioc.stopped());

    const char* curl_ver = curl_version();
    ASSERT_NE(curl_ver, nullptr);
    EXPECT_FALSE(std::string(curl_ver).empty());
}

TEST(SmokeTest, ServerConfigLoadsDefaultsAndEnvOverrides) {
    setenv("PORT", "9090", 1);
    setenv("INDEX_THREADS", "8", 1);
    setenv("OLLAMA_MODEL", "qwen2.5:0.5b", 1);

    const auto cfg = core::ServerConfig::from_env();
    EXPECT_EQ(cfg.port, 9090);
    EXPECT_EQ(cfg.index_threads, 8U);
    EXPECT_EQ(cfg.ollama_model, "qwen2.5:0.5b");

    unsetenv("PORT");
    unsetenv("INDEX_THREADS");
    unsetenv("OLLAMA_MODEL");
}

TEST(SmokeTest, ServerConfigCliOverridesEnv) {
    setenv("PORT", "9090", 1);
    char prog[] = "search_server";
    char flag_port[] = "--port";
    char val_port[] = "8181";
    char flag_threads[] = "--index-threads";
    char val_threads[] = "6";
    char* argv[] = {prog, flag_port, val_port, flag_threads, val_threads};

    const auto cfg = core::ServerConfig::from_args_and_env(5, argv);
    EXPECT_EQ(cfg.port, 8181);
    EXPECT_EQ(cfg.index_threads, 6U);

    unsetenv("PORT");
}

} // namespace
