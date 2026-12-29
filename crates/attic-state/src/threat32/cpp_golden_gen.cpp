#include <iostream>
#include <cstdio>
#include <string>
#include <sstream>
#include <vector>
#include "attacks.h"
#include "bitboard.h"
#include "position.h"
#include "movegen.h"
#include "usi.h"
#include "nagisa_shuffle_salts.h"
using namespace YaneuraOu;

static u64 rs = 0x9E3779B97F4A7C15ULL;
static u64 rnd() { rs ^= rs >> 12; rs ^= rs << 25; rs ^= rs >> 27; return rs * 2685821657736338717ULL; }

static void dump(const Position& pos, const std::string& op) {
    HASH_KEY k = pos.key();
    int sh = pos.nagisa_shuffle();
    printf("%s %016llx %016llx %d %016llx %016llx %016llx %016llx %d\n", op.c_str(),
        (unsigned long long)k.extract64<1>(), (unsigned long long)k.extract64<0>(), sh,
        (unsigned long long)u64(pos.pawn_key()), (unsigned long long)u64(pos.minor_piece_key()),
        (unsigned long long)u64(pos.non_pawn_key(WHITE)), (unsigned long long)u64(pos.non_pawn_key(BLACK)),
        int(pos.is_repetition(16)));
}
static const int TH[] = {-1000, -300, -90, -1, 0, 1, 90, 173, 300, 683, 1000};

static void see_dump(const Position& pos) {
    for (auto m : MoveList<LEGAL_ALL>(pos)) {
        unsigned mask = 0;
        for (int i = 0; i < 11; ++i) if (pos.see_ge(m, TH[i])) mask |= 1u << i;
        printf("S %s %x\n", to_usi_string(m).c_str(), mask);
    }
}

int main() {
    Bitboards::init(); Attacks::init(); Position::init();
    std::string line;
    int game = 0;
    while (std::getline(std::cin, line)) {
        if (line.empty() || line[0]=='#') continue;
        // "R <steps> <sfen>" random, or "L <sfen> | moves..." scripted
        Position pos;
        std::vector<Move> played;
        if (line[0] == 'R') {
            size_t p1 = line.find(' ', 2);
            int steps = std::stoi(line.substr(2, p1 - 2));
            std::string sfen = line.substr(p1 + 1);
            pos.set(sfen);
            printf("G %s\n", sfen.c_str());
            dump(pos, "I -");
            rs = 0x9E3779B97F4A7C15ULL + 7919 * (++game);
            for (int s = 0; s < steps; ++s) {
                if (s % 5 == 0) see_dump(pos);
                u64 r = rnd() % 48;
                if (r < 3 && !pos.checkers() && (played.empty() || played.back() != Move::null())) {
                    pos.do_null_move(); played.push_back(Move::null()); dump(pos, "N null"); continue;
                }
                if (r < 6 && !played.empty()) {
                    Move m = played.back(); played.pop_back();
                    if (m == Move::null()) pos.undo_null_move(); else pos.undo_move(m);
                    dump(pos, "U undo"); continue;
                }
                MoveList<LEGAL_ALL> ml(pos);
                if (ml.size() == 0) break;
                std::vector<Move> quiet;
                for (auto m : ml) {
                    if (!m.is_drop() && pos.piece_on(m.to_sq()) == NO_PIECE && type_of(pos.piece_on(m.from_sq())) != PAWN)
                        quiet.push_back(m);
                }
                Move m;
                if (r < 30 && !quiet.empty()) m = quiet[rnd() % quiet.size()];
                else m = *(ml.begin() + rnd() % ml.size());
                pos.do_move(m); played.push_back(m);
                dump(pos, "M " + to_usi_string(m));
            }
        } else {
            size_t bar = line.find('|');
            std::string sfen = line.substr(2, bar - 2);
            while (!sfen.empty() && sfen.back()==' ') sfen.pop_back();
            pos.set(sfen);
            printf("G %s\n", sfen.c_str());
            dump(pos, "I -");
            std::istringstream ss(line.substr(bar + 1));
            std::string tok;
            while (ss >> tok) {
                if (tok == "see") { see_dump(pos); continue; }
                if (tok == "undo") {
                    Move m = played.back(); played.pop_back();
                    if (m == Move::null()) pos.undo_null_move(); else pos.undo_move(m);
                    dump(pos, "U undo"); continue;
                }
                if (tok == "null") { pos.do_null_move(); played.push_back(Move::null()); dump(pos, "N null"); continue; }
                Move m = USIEngine::to_move(pos, tok);
                if (m == Move::none()) { fprintf(stderr, "BAD %s\n", tok.c_str()); return 1; }
                pos.do_move(m); played.push_back(m);
                dump(pos, "M " + tok);
            }
        }
        printf("E\n");
    }
}
