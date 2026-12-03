# Bring your squad

A public team ID or Points page URL is enough for a lineup. You can also attach a screenshot or list of your 15 players to your coding agent. The agent uses the current official catalogue to resolve names. Your agent provider handles attachments according to its own settings. Touchline's CLI reads the resulting JSON locally.

For direct file input, use the shape below. These IDs belong to the synthetic demo. For your own team use current official player IDs, season and target gameweek. Running the file with `--demo --squad` tests the format offline.

```json
{
  "season": "2026/27",
  "gameweek": 8,
  "player_ids": [1, 5, 6, 7, 15, 16, 17, 18, 25, 26, 27, 2, 8, 9, 19]
}
```

The tool selects the formation and bench order. IDs must identify 2 goalkeepers, 5 defenders, 5 midfielders and 3 forwards. For transfers add the current facts below. Keep money in integer tenths of a million, so £1.5m is `15`.

| Optional field | Meaning |
| --- | --- |
| `bank_units` | Current bank after transfers already made |
| `free_transfers_at_event_start` | Inventory before this gameweek's moves |
| `transfers_made_this_event` | Number already executed |
| `confirmed_hit_points` | Positive cost already committed |
| `current_chip` | Confirmed active chip, or the string `"none"` |
| `selling_prices` | Object mapping each owned ID (as a string) to its current personal selling price in tenths |

With incomplete finances the report gives a lineup and lists the missing facts. Wildcard and Free Hit uploads receive lineup analysis for the supplied squad. Run again with a reconciled persistent squad for future decisions. Keep personal files in ignored `data/`.
