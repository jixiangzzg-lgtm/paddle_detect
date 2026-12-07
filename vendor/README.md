# vendor/ppdet-b25522a.tar.gz

PaddleDetection 源码快照，固定 commit `b25522a0f4bde8c80603f3ba5e3472059972e3b5`，不含 `.git`。

为什么 vendor：

- 构建环境访问 GitHub 不稳定（git fetch / codeload 均可能超时或 HTTP/2 中断）；
- 镜像需要离线可重建，且必须与历史训练环境完全一致的 commit。

Dockerfile 中的用法：

```dockerfile
COPY vendor/ppdet-b25522a.tar.gz /tmp/ppdet.tar.gz
RUN mkdir -p /opt/PaddleDetection \
    && tar -xzf /tmp/ppdet.tar.gz -C /opt/PaddleDetection \
    && rm -f /tmp/ppdet.tar.gz
```

随后应用 `patches/ppdet_server6.patch`（best/last 保存策略 + NumPy2 兼容）。

更新该快照：

```bash
git clone --filter=blob:none https://github.com/PaddlePaddle/PaddleDetection.git /tmp/ppdet-new
cd /tmp/ppdet-new && git fetch --depth 1 origin <new-commit> && git checkout FETCH_HEAD
tar -czf vendor/ppdet-<short>.tar.gz --exclude=.git -C /tmp/ppdet-new .
```

PaddleDetection 使用 Apache-2.0 许可，版权归 PaddlePaddle 作者所有。