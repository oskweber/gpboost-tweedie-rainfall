// Minimal stand-in for LightGBM/utils/log.h, enough to compile src/GPBoost/DF_utils.cpp of GPBoost on its own
#ifndef TW_STUB_LOG_H_
#define TW_STUB_LOG_H_
#include <stdexcept>
namespace LightGBM {
struct Log {
	template <typename... Args>
	static void Fatal(const char* msg, Args...) { throw std::runtime_error(msg); }
};
}  // namespace LightGBM
#define CHECK(condition) if (!(condition)) LightGBM::Log::Fatal("Check failed: " #condition);
#endif
