/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_aclnn_flash_attention_score_grad.cpp
 * \brief
 */

#include <algorithm>
#include <iostream>
#include <fstream>
#include <vector>
#include <cstdint>
#include <cmath>
#include <sys/types.h>
#include <sys/stat.h>
#include <unistd.h>
#include <fcntl.h>

#include "acl/acl.h"
#include "aclnnop/aclnn_flash_attention_score_grad.h"


#define INFO_LOG(fmt, args...) fprintf(stdout, "[INFO]  " fmt "\n", ##args)
#define WARN_LOG(fmt, args...) fprintf(stdout, "[WARN]  " fmt "\n", ##args)
#define ERROR_LOG(fmt, args...) fprintf(stderr, "[ERROR]  " fmt "\n", ##args)


#define CHECK_RET(cond, return_expr)                                                                                   \
    do {                                                                                                               \
        if (!(cond)) {                                                                                                 \
            return_expr;                                                                                               \
        }                                                                                                              \
    } while (0)

#define LOG_PRINT(message, ...)                                                                                        \
    do {                                                                                                               \
        printf(message, ##__VA_ARGS__);                                                                                \
    } while (0)

bool ReadFile(const std::string &filePath, size_t fileSize, void *buffer, size_t bufferSize)
{
    std::cout << "-- start read file " << filePath << std::endl;
    struct stat sBuf;
    int fileStatus = stat(filePath.data(), &sBuf);
    if (fileStatus == -1) {
        ERROR_LOG("failed to get file %s", filePath.c_str());
        return false;
    }
    if (S_ISREG(sBuf.st_mode) == 0) {
        ERROR_LOG("%s is not a file, please enter a file", filePath.c_str());
        return false;
    }

    std::ifstream file;
    file.open(filePath, std::ios::binary);
    if (!file.is_open()) {
        ERROR_LOG("Open file failed. path = %s", filePath.c_str());
        return false;
    }

    std::filebuf *buf = file.rdbuf();
    size_t size = buf->pubseekoff(0, std::ios::end, std::ios::in);
    if (size == 0) {
        ERROR_LOG("file size is 0");
        file.close();
        return false;
    }
    if (size > bufferSize) {
        ERROR_LOG("file size is larger than buffer size");
        file.close();
        return false;
    }
    buf->pubseekpos(0, std::ios::in);
    buf->sgetn(static_cast<char *>(buffer), size);
    fileSize = size;
    file.close();
    std::cout << "-- end read file " << filePath << " ok" << std::endl;
    return true;
}

bool WriteFile(const std::string &filePath, const void *buffer, size_t size)
{
    std::cout << "-- start write file " << filePath << std::endl;
    if (buffer == nullptr) {
        ERROR_LOG("Write file failed. buffer is nullptr");
        return false;
    }

    int fd = open(filePath.c_str(), O_RDWR | O_CREAT | O_TRUNC, S_IRUSR | S_IWRITE);
    if (fd < 0) {
        ERROR_LOG("Open file failed. path = %s", filePath.c_str());
        return false;
    }

    auto writeSize = write(fd, buffer, size);
    (void)close(fd);
    if (writeSize != size) {
        ERROR_LOG("Write file Failed.");
        return false;
    }

    std::cout << "-- write " << filePath << " ok" << std::endl;

    return true;
}

int64_t GetShapeSize(const std::vector<int64_t> &shape)
{
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

void PrintOutResult(std::vector<int64_t> &shape, void **deviceAddr)
{
    auto size = GetShapeSize(shape);
    std::vector<float> resultData(size, 0);
    auto ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), *deviceAddr,
                           size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return);
    for (int64_t i = 0; i < size; i++) {
        LOG_PRINT("mean result[%ld] is: %f\n", i, resultData[i]);
    }
}


void PrintOutResult(std::vector<int64_t> &shape, void **deviceAddr, const std::string &filename)
{
    auto size = GetShapeSize(shape);
    std::vector<aclFloat16> resultData(size, 0);
    auto ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), *deviceAddr,
                           size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return);
    void **output1 = (void **)(&resultData);
    WriteFile(filename, *output1, size * sizeof(resultData[0]));
}

int Init(int32_t deviceId, aclrtStream *stream)
{
    // 固定写法，AscendCL初始化
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T> &hostData, const std::vector<int64_t> &shape, void **deviceAddr,
                    aclDataType dataType, aclTensor **tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    // 调用aclrtMalloc申请device侧内存
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    // 调用aclrtMemcpy将host侧数据拷贝到device侧内存上
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    // 计算连续tensor的strides
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    // 调用aclCreateTensor接口创建aclTensor
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return 0;
}

int main()
{
    // 1. （固定写法）device/stream初始化，参考AscendCL对外接口列表
    // 根据自己的实际device填写deviceId
    int32_t deviceId = 0;
    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // 2. 构造输入与输出，需要根据API的接口自定义构造, 跟 python 脚本保持一致
    int64_t B = 2;
    int64_t N1 = 2;
    int64_t N2 = 2;
    int64_t S1 = 4;  // 40
    int64_t S2 = 4;  // 40
    int64_t D = 128; // 128
    int64_t H1 = N1 * D;
    int64_t H2 = N2 * D;

    // b = 2
    // n = 2
    // sq = 40
    // skv = 40
    // d = 128
    // scale = 0.7

    // q = torch.rand(b, n, sq, d).to(torch.float32)
    // k = torch.rand(b, n, skv, d).to(torch.float32)
    // v = torch.rand(b, n, skv, d).to(torch.float32)
    // pse = torch.zeros(1, 1, sq, skv).to(torch.float32)
    // dx = torch.rand(b, n, sq, d).to(torch.float32)

    // input_q shape:  torch.Size([1, 1, 4, 128])
    // input_k shape:  torch.Size([1, 1, 4, 128])
    // input_v shape:  torch.Size([1, 1, 4, 128])
    // input_pse shape:  torch.Size([1, 1, 4, 4])
    // input_dx shape:  torch.Size([1, 1, 4, 128])
    // input_atten_in shape:  torch.Size([1, 1, 4, 128])
    // input_x_max shape:  torch.Size([1, 1, 4, 1])
    // input_x_sum shape:  torch.Size([1, 1, 4, 1])
    // grad_q_golden shape:  torch.Size([1, 1, 4, 128])
    // grad_k_golden shape:  torch.Size([1, 1, 4, 128])
    // grad_v_golden shape:  torch.Size([1, 1, 4, 128])
    // grad_pse_golden shape:  torch.Size([1, 1, 4, 4])


    int64_t q_size = S1 * B * H1;
    int64_t kv_size = S2 * B * H2;
    int64_t pse_size = N1 * S1 * S2; // 1NSS , H = ND
    int64_t atten_mask_size = S1 * S2;
    int64_t softmax_size = B * N1 * S1 * 8;

    std::vector<int64_t> qShape = {B, N1, S1, D};    // {S1, B, H1};
    std::vector<int64_t> kShape = {B, N2, S2, D};    // {S2, B, H2};
    std::vector<int64_t> vShape = {B, N2, S2, D};    // {S2, B, H2};
    std::vector<int64_t> dxShape = {B, N1, S1, D};   // {S1, B, H1};
    std::vector<int64_t> pseShape = {1, N1, S1, S2}; //  [1, N, S, S]
    std::vector<int64_t> attenmaskShape = {S1, S2};
    std::vector<int64_t> softmaxMaxShape = {
        B, N1, S1, 8}; // {B, N1, S1, 8}; 关于softmaxMax与softmaxSum参数的约束：输入格式固定为[B, N, S, 8]
    std::vector<int64_t> softmaxSumShape = {B, N1, S1, 8};  // {B, N1, S1, 8};
    std::vector<int64_t> attentionInShape = {B, N1, S1, D}; // {S1, B, H1};

    std::vector<int64_t> dqShape = {B, N1, S1, D};    // {S1, B, H1};
    std::vector<int64_t> dkShape = {B, N2, S2, D};    // {S2, B, H2};
    std::vector<int64_t> dvShape = {B, N2, S2, D};    // {S2, B, H2};
    std::vector<int64_t> dpseShape = {1, N1, S1, S2}; // ??

    void *qDeviceAddr = nullptr;
    void *kDeviceAddr = nullptr;
    void *vDeviceAddr = nullptr;
    void *dxDeviceAddr = nullptr;
    void *pseDeviceAddr = nullptr; // + pse
    void *attenmaskDeviceAddr = nullptr;
    void *softmaxMaxDeviceAddr = nullptr;
    void *softmaxSumDeviceAddr = nullptr;
    void *attentionInDeviceAddr = nullptr;
    void *dqDeviceAddr = nullptr;
    void *dkDeviceAddr = nullptr;
    void *dvDeviceAddr = nullptr;
    void *dpseDeviceAddr = nullptr; // + dpse

    aclTensor *q = nullptr;
    aclTensor *k = nullptr;
    aclTensor *v = nullptr;
    aclTensor *dx = nullptr;
    aclTensor *pse = nullptr; // + pse
    aclTensor *dropMask = nullptr;
    aclTensor *padding = nullptr;
    aclTensor *attenmask = nullptr;
    aclTensor *softmaxMax = nullptr;
    aclTensor *softmaxSum = nullptr;
    aclTensor *softmaxIn = nullptr;
    aclTensor *attentionIn = nullptr;
    aclTensor *dq = nullptr;
    aclTensor *dk = nullptr;
    aclTensor *dv = nullptr;
    aclTensor *dpse = nullptr; // + dpse

    //   // 样例
    //   size_t inputXShapeSize = inputXShape[0] * inputXShape[1];
    //   size_t outputZShapeSize = outputZShape[0] * outputZShape[1];
    //   std::vector<aclFloat16> inputXHostData(inputXShape[0] * inputXShape[1]);
    //   std::vector<aclFloat16> inputYHostData(inputYShape[0] * inputYShape[1]);
    //   std::vector<aclFloat16> outputZHostData(outputZShape[0] * outputZShape[1]);
    //   size_t dataType = sizeof(uint16_t);
    //   size_t fileSize = 0;
    //   void ** input1=(void **)(&inputXHostData);
    //   void ** input2=(void **)(&inputYHostData);
    //   //读取数据
    //   ReadFile("../input/input_x.bin", fileSize, *input1, inputXShapeSize * dataType);
    //   ReadFile("../input/input_y.bin", fileSize, *input2, inputXShapeSize * dataType);


    size_t fileSize = 0;

    size_t dataTypeF16 = sizeof(uint16_t); // for fp32, uint16_t for fp16/bf16
    size_t dataTypeF32 = sizeof(uint32_t); // for fp32, uint16_t for fp16/bf16
    std::vector<aclFloat16> qHostData(q_size, 1);
    void **q_input = (void **)(&qHostData);
    ReadFile("../input/input_q.bin", fileSize, *q_input, q_size * dataTypeF16);

    std::vector<aclFloat16> kHostData(kv_size, 1);
    void **k_input = (void **)(&kHostData);
    ReadFile("../input/input_k.bin", fileSize, *k_input, kv_size * dataTypeF16);

    std::vector<aclFloat16> vHostData(kv_size, 1);
    void **v_input = (void **)(&vHostData);
    ReadFile("../input/input_v.bin", fileSize, *v_input, kv_size * dataTypeF16);

    // pse
    std::vector<aclFloat16> pseHostData(pse_size, 1);
    void **pse_input = (void **)(&pseHostData);
    ReadFile("../input/input_pse.bin", fileSize, *pse_input, pse_size * dataTypeF16);

    std::vector<aclFloat16> dxHostData(q_size, 1);
    void **dx_input = (void **)(&dxHostData);
    ReadFile("../input/input_dx.bin", fileSize, *dx_input, q_size * dataTypeF16);


    std::vector<uint8_t> attenmaskHostData(atten_mask_size, 0);

    std::vector<float> softmaxMaxHostData(softmax_size, 3.0);
    void **x_max_input = (void **)(&softmaxMaxHostData);
    ReadFile("../input/input_x_max.bin", fileSize, *x_max_input, softmax_size * dataTypeF32);


    std::vector<float> softmaxSumHostData(softmax_size, 3.0);
    void **x_sum_input = (void **)(&softmaxSumHostData);
    ReadFile("../input/input_x_sum.bin", fileSize, *x_sum_input, softmax_size * dataTypeF32);


    std::vector<aclFloat16> attentionInHostData(q_size, 1);
    void **atten_in_input = (void **)(&attentionInHostData);
    ReadFile("../input/input_atten_in.bin", fileSize, *atten_in_input, q_size * dataTypeF16);


    std::vector<aclFloat16> dqHostData(q_size, 0);
    std::vector<aclFloat16> dkHostData(kv_size, 0);
    std::vector<aclFloat16> dvHostData(kv_size, 0);
    std::vector<aclFloat16> dpseHostData(pse_size, 0); // pse [1,N,S,S]

    ret = CreateAclTensor(qHostData, qShape, &qDeviceAddr, aclDataType::ACL_FLOAT16, &q); // ACL_FLOAT16  ACL_BF16
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(kHostData, kShape, &kDeviceAddr, aclDataType::ACL_FLOAT16, &k);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(vHostData, vShape, &vDeviceAddr, aclDataType::ACL_FLOAT16, &v);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(dxHostData, dxShape, &dxDeviceAddr, aclDataType::ACL_FLOAT16, &dx);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(pseHostData, pseShape, &pseDeviceAddr, aclDataType::ACL_FLOAT16, &pse); // pse
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    // ret = CreateAclTensor(attenmaskHostData, attenmaskShape, &attenmaskDeviceAddr, aclDataType::ACL_UINT8,
    // &attenmask); //set attenmask null CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(softmaxMaxHostData, softmaxMaxShape, &softmaxMaxDeviceAddr, aclDataType::ACL_FLOAT,
                          &softmaxMax);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(softmaxSumHostData, softmaxSumShape, &softmaxSumDeviceAddr, aclDataType::ACL_FLOAT,
                          &softmaxSum);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(attentionInHostData, attentionInShape, &attentionInDeviceAddr, aclDataType::ACL_FLOAT16,
                          &attentionIn);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(dqHostData, dqShape, &dqDeviceAddr, aclDataType::ACL_FLOAT16, &dq);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(dkHostData, dkShape, &dkDeviceAddr, aclDataType::ACL_FLOAT16, &dk);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(dvHostData, dvShape, &dvDeviceAddr, aclDataType::ACL_FLOAT16, &dv);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(dpseHostData, dpseShape, &dpseDeviceAddr, aclDataType::ACL_FLOAT16, &dpse); // dpse
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    std::vector<int64_t> prefixOp = {0};
    aclIntArray *prefix = aclCreateIntArray(prefixOp.data(), 1);
    std::vector<int64_t> qStartIdxOp = {0};
    std::vector<int64_t> kvStartIdxOp = {0};
    aclIntArray *qStartIdx = aclCreateIntArray(qStartIdxOp.data(), 1);
    aclIntArray *kvStartIdx = aclCreateIntArray(kvStartIdxOp.data(), 1);
    double scaleValue = 0.7; // same as python side 0.7, 1.0/sqrt(128);
    double keepProb = 1.0;
    int64_t preTokens = INT32_MAX;
    int64_t nextTokens = INT32_MAX;
    int64_t headNum = N1;
    int64_t innerPrecise = 0;
    int64_t sparseMode = 0;
    int64_t pseType = 1;
    char layOut[5] = {'B', 'N', 'S', 'D', 0}; // {'S', 'B', 'H', 0};

    // 3. 调用CANN算子库API，需要修改为具体的Api名称
    uint64_t workspaceSize = 0;
    aclOpExecutor *executor;

    // 调用aclnnFlashAttentionScoreGradV2第一段接口
    ret = aclnnFlashAttentionScoreGradV2GetWorkspaceSize(
        q, k, v, dx, pse, dropMask, padding, attenmask, softmaxMax, softmaxSum, softmaxIn, attentionIn, prefix,
        qStartIdx, kvStartIdx, scaleValue, keepProb, preTokens, nextTokens, headNum, layOut, innerPrecise, sparseMode,
        pseType, dq, dk, dv, dpse, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnFlashAttentionScoreGradV2GetWorkspaceSize failed. ERROR: %d\n", ret);
              return ret);

    // 根据第一段接口计算出的workspaceSize申请device内存
    void *workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }

    // 调用aclnnFlashAttentionScoreGradV2第二段接口
    ret = aclnnFlashAttentionScoreGradV2(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnFlashAttentionScoreGradV2 failed. ERROR: %d\n", ret); return ret);

    // 4. （固定写法）同步等待任务执行结束
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);

    // 5. 获取输出的值，将device侧内存上的结果拷贝至host侧，需要根据具体API的接口定义修改
    //   PrintOutResult(dqShape, &dqDeviceAddr);
    //   PrintOutResult(dkShape, &dkDeviceAddr);
    //   PrintOutResult(dvShape, &dvDeviceAddr);
    PrintOutResult(dqShape, &dqDeviceAddr, "../output/output_dq.bin");
    PrintOutResult(dkShape, &dkDeviceAddr, "../output/output_dk.bin");
    PrintOutResult(dvShape, &dvDeviceAddr, "../output/output_dv.bin");
    PrintOutResult(dpseShape, &dpseDeviceAddr, "../output/output_dpse.bin");

    // 6. 释放aclTensor和aclScalar，需要根据具体API的接口定义修改
    aclDestroyTensor(q);
    aclDestroyTensor(k);
    aclDestroyTensor(v);
    aclDestroyTensor(dx);
    aclDestroyTensor(pse); // + pse
    aclDestroyTensor(attenmask);
    aclDestroyTensor(softmaxMax);
    aclDestroyTensor(softmaxSum);
    aclDestroyTensor(attentionIn);
    aclDestroyTensor(dq);
    aclDestroyTensor(dk);
    aclDestroyTensor(dv);
    aclDestroyTensor(dpse); // + dpse
    aclDestroyIntArray(prefix);
    aclDestroyIntArray(qStartIdx);
    aclDestroyIntArray(kvStartIdx);

    // 7. 释放device资源
    aclrtFree(qDeviceAddr);
    aclrtFree(kDeviceAddr);
    aclrtFree(vDeviceAddr);
    aclrtFree(dxDeviceAddr);
    aclrtFree(pseDeviceAddr); // + pse
    aclrtFree(attenmaskDeviceAddr);
    aclrtFree(softmaxMaxDeviceAddr);
    aclrtFree(softmaxSumDeviceAddr);
    aclrtFree(attentionInDeviceAddr);
    aclrtFree(dqDeviceAddr);
    aclrtFree(dkDeviceAddr);
    aclrtFree(dvDeviceAddr);
    aclrtFree(dpseDeviceAddr); // + dpse
    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return 0;
}
