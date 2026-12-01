-- "See full profile" on a friend's card: this week's sessions and the latest match reviews, worked out by the app from what
-- it logged ({ week: [{ d, k, m, t }], matches: [{ d, us, them, r, g, a }] }). Same rule as the rest of the profile:
-- only you and accepted friends read it (policy "profiles: me and my friends read", 0005). The database only keeps it small.
alter table public.profiles add column if not exists recent jsonb not null default '{}'::jsonb;
alter table public.profiles drop constraint if exists profiles_recent_small;
alter table public.profiles add constraint profiles_recent_small
  check (jsonb_typeof(recent) = 'object' and pg_column_size(recent) < 4000);
