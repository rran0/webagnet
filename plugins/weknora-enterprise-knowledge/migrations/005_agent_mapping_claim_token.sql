ALTER TABLE agent_mapping_claims ADD COLUMN token TEXT;
UPDATE agent_mapping_claims
SET token = lower(hex(randomblob(16)))
WHERE token IS NULL;
