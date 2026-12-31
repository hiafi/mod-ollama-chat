-- Personality templates: how a bot types (style) apart from what it likes to talk about (interests, brought in when a
-- message contains one of the comma-separated interest_keywords, or now and then), and its share in the random
-- assignment (weight). A row with an empty style keeps using its whole prompt.
ALTER TABLE `mod_ollama_chat_personality_templates`
  ADD COLUMN `style` VARCHAR(512) NOT NULL DEFAULT '',
  ADD COLUMN `interests` VARCHAR(512) NOT NULL DEFAULT '',
  ADD COLUMN `interest_keywords` VARCHAR(512) NOT NULL DEFAULT '',
  ADD COLUMN `weight` INT UNSIGNED NOT NULL DEFAULT 100;

-- manual: 1 = set by hand with .ollama personality set.
-- weighted: 1 = rolled with the template weights. A row with neither comes from a build that did not know the weights;
-- once templates have different weights it is ignored, and the bot rolls again.
ALTER TABLE `mod_ollama_chat_personality`
  ADD COLUMN `manual` TINYINT(1) NOT NULL DEFAULT 0,
  ADD COLUMN `weighted` TINYINT(1) NOT NULL DEFAULT 0;
