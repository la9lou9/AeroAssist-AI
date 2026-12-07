"""Secure document ingestion using system certificates."""

import truststore

# Enable native system certificate verification
# before importing the ingestion module.
truststore.inject_into_ssl()

from src.rag.ingest import main


if __name__ == "__main__":
    main()