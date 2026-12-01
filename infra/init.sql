-- 容器首次启动时自动执行（仅在数据卷为空时运行一次）。
CREATE EXTENSION IF NOT EXISTS vector;

-- 便于排查：看看版本
DO $$
BEGIN
  RAISE NOTICE 'pgvector version: %', (SELECT extversion FROM pg_extension WHERE extname = 'vector');
END $$;
